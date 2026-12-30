#include <cstdio>
#include <type_traits>
#include "modified_mooney_rivlin_d3_tensor_product_local.hpp"
#include "modified_mooney_rivlin_d3_tensor_product_hessian.hpp"
#include "line_p3_q4.hpp"
#include "quad_line_q4.hpp"
#include "line_p3_q5.hpp"
#include "quad_line_q5.hpp"
#include "geometry_kernels.hpp"
#include "kernel_diagnostics.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstdint>
#include <cstdlib>
#include "packed_thread_scratch.hpp"
#include "element_share.hpp"
#include "macro_lattice.hpp"
#include "owner_computes.hpp"
#include "macro_assembly.hpp"

namespace sfem {
namespace codegen {

template <typename s_t, typename g_t, int VS>
SFEM_INLINE const s_t *ageom_stream(
    const int,
    const g_t *const RSTR source,
    s_t *const RSTR,
    std::true_type) {
  return source;
}

template <typename s_t, typename g_t, int VS>
SFEM_INLINE const s_t *ageom_stream(
    const int ne,
    const g_t *const RSTR source,
    s_t *const RSTR converted,
    std::false_type) {
  #pragma omp simd
  for (int lane = 0; lane < ne; ++lane) {
    converted[lane] = s_t(source[lane]);
  }
  return converted;
}

} // namespace codegen
} // namespace sfem

namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_proteus_hex64_objective_soa_diagnostics_data = {
  "modified_mooney_rivlin_proteus_hex64_objective_soa",
  "PROTEUS_HEX64",
  3,
  125,
  64,
  16,
  5,
  10,
  40,
  5,
  3,
  192,
  0,
  0,
  0,
  1,
  1,
  {18177, 21440, 128, 0, 64, 0, 64, 0},
  {43311, 51310, 250, 0, 125, 0, 125, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *modified_mooney_rivlin_proteus_hex64_objective_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_proteus_hex64_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_objective_steps_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const int nsteps,
    const s_t *const RSTR steps,
    s_t *const RSTR value
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    const int n_along = nsteps == 1 && steps[0] == s_t(0) ? 0 : VS;
    s_t *const RSTR pk_h = n_along ? sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)n_macro_nodes * VS) : pk_u;
    const s_t *const h_components[NC] = {hx, hy, hz};
    s_t *const RSTR pk_value = sfem::codegen::thread_scratch<s_t>(3, (size_t)nsteps * (size_t)1 * VS);

    const sfem::codegen::ElementShare share(0, nelements);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int lane = 0; lane < n_along; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * h_stride;
          for (int d = 0; d < NC; ++d) pk_h[(k * NC + d) * VS + lane] = h_components[d][at];
        }
      }
      for (int k = 0; k < nsteps * VS; ++k) pk_value[k] = s_t(0);

      s_t of_macro[10][VS];
      for (int k = 0; k < 10; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_jacs[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[10][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR badj0 = of_shape[0];
        const s_t *const RSTR badj1 = of_shape[1];
        const s_t *const RSTR badj2 = of_shape[2];
        const s_t *const RSTR badj3 = of_shape[3];
        const s_t *const RSTR badj4 = of_shape[4];
        const s_t *const RSTR badj5 = of_shape[5];
        const s_t *const RSTR badj6 = of_shape[6];
        const s_t *const RSTR badj7 = of_shape[7];
        const s_t *const RSTR badj8 = of_shape[8];
        const s_t *const RSTR bdet0 = of_shape[9];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS, pk_h + (at[4] * NC + 0) * VS, pk_h + (at[4] * NC + 1) * VS, pk_h + (at[4] * NC + 2) * VS, pk_h + (at[5] * NC + 0) * VS, pk_h + (at[5] * NC + 1) * VS, pk_h + (at[5] * NC + 2) * VS, pk_h + (at[6] * NC + 0) * VS, pk_h + (at[6] * NC + 1) * VS, pk_h + (at[6] * NC + 2) * VS, pk_h + (at[7] * NC + 0) * VS, pk_h + (at[7] * NC + 1) * VS, pk_h + (at[7] * NC + 2) * VS, pk_h + (at[8] * NC + 0) * VS, pk_h + (at[8] * NC + 1) * VS, pk_h + (at[8] * NC + 2) * VS, pk_h + (at[9] * NC + 0) * VS, pk_h + (at[9] * NC + 1) * VS, pk_h + (at[9] * NC + 2) * VS, pk_h + (at[10] * NC + 0) * VS, pk_h + (at[10] * NC + 1) * VS, pk_h + (at[10] * NC + 2) * VS, pk_h + (at[11] * NC + 0) * VS, pk_h + (at[11] * NC + 1) * VS, pk_h + (at[11] * NC + 2) * VS, pk_h + (at[12] * NC + 0) * VS, pk_h + (at[12] * NC + 1) * VS, pk_h + (at[12] * NC + 2) * VS, pk_h + (at[13] * NC + 0) * VS, pk_h + (at[13] * NC + 1) * VS, pk_h + (at[13] * NC + 2) * VS, pk_h + (at[14] * NC + 0) * VS, pk_h + (at[14] * NC + 1) * VS, pk_h + (at[14] * NC + 2) * VS, pk_h + (at[15] * NC + 0) * VS, pk_h + (at[15] * NC + 1) * VS, pk_h + (at[15] * NC + 2) * VS, pk_h + (at[16] * NC + 0) * VS, pk_h + (at[16] * NC + 1) * VS, pk_h + (at[16] * NC + 2) * VS, pk_h + (at[17] * NC + 0) * VS, pk_h + (at[17] * NC + 1) * VS, pk_h + (at[17] * NC + 2) * VS, pk_h + (at[18] * NC + 0) * VS, pk_h + (at[18] * NC + 1) * VS, pk_h + (at[18] * NC + 2) * VS, pk_h + (at[19] * NC + 0) * VS, pk_h + (at[19] * NC + 1) * VS, pk_h + (at[19] * NC + 2) * VS, pk_h + (at[20] * NC + 0) * VS, pk_h + (at[20] * NC + 1) * VS, pk_h + (at[20] * NC + 2) * VS, pk_h + (at[21] * NC + 0) * VS, pk_h + (at[21] * NC + 1) * VS, pk_h + (at[21] * NC + 2) * VS, pk_h + (at[22] * NC + 0) * VS, pk_h + (at[22] * NC + 1) * VS, pk_h + (at[22] * NC + 2) * VS, pk_h + (at[23] * NC + 0) * VS, pk_h + (at[23] * NC + 1) * VS, pk_h + (at[23] * NC + 2) * VS, pk_h + (at[24] * NC + 0) * VS, pk_h + (at[24] * NC + 1) * VS, pk_h + (at[24] * NC + 2) * VS, pk_h + (at[25] * NC + 0) * VS, pk_h + (at[25] * NC + 1) * VS, pk_h + (at[25] * NC + 2) * VS, pk_h + (at[26] * NC + 0) * VS, pk_h + (at[26] * NC + 1) * VS, pk_h + (at[26] * NC + 2) * VS, pk_h + (at[27] * NC + 0) * VS, pk_h + (at[27] * NC + 1) * VS, pk_h + (at[27] * NC + 2) * VS, pk_h + (at[28] * NC + 0) * VS, pk_h + (at[28] * NC + 1) * VS, pk_h + (at[28] * NC + 2) * VS, pk_h + (at[29] * NC + 0) * VS, pk_h + (at[29] * NC + 1) * VS, pk_h + (at[29] * NC + 2) * VS, pk_h + (at[30] * NC + 0) * VS, pk_h + (at[30] * NC + 1) * VS, pk_h + (at[30] * NC + 2) * VS, pk_h + (at[31] * NC + 0) * VS, pk_h + (at[31] * NC + 1) * VS, pk_h + (at[31] * NC + 2) * VS, pk_h + (at[32] * NC + 0) * VS, pk_h + (at[32] * NC + 1) * VS, pk_h + (at[32] * NC + 2) * VS, pk_h + (at[33] * NC + 0) * VS, pk_h + (at[33] * NC + 1) * VS, pk_h + (at[33] * NC + 2) * VS, pk_h + (at[34] * NC + 0) * VS, pk_h + (at[34] * NC + 1) * VS, pk_h + (at[34] * NC + 2) * VS, pk_h + (at[35] * NC + 0) * VS, pk_h + (at[35] * NC + 1) * VS, pk_h + (at[35] * NC + 2) * VS, pk_h + (at[36] * NC + 0) * VS, pk_h + (at[36] * NC + 1) * VS, pk_h + (at[36] * NC + 2) * VS, pk_h + (at[37] * NC + 0) * VS, pk_h + (at[37] * NC + 1) * VS, pk_h + (at[37] * NC + 2) * VS, pk_h + (at[38] * NC + 0) * VS, pk_h + (at[38] * NC + 1) * VS, pk_h + (at[38] * NC + 2) * VS, pk_h + (at[39] * NC + 0) * VS, pk_h + (at[39] * NC + 1) * VS, pk_h + (at[39] * NC + 2) * VS, pk_h + (at[40] * NC + 0) * VS, pk_h + (at[40] * NC + 1) * VS, pk_h + (at[40] * NC + 2) * VS, pk_h + (at[41] * NC + 0) * VS, pk_h + (at[41] * NC + 1) * VS, pk_h + (at[41] * NC + 2) * VS, pk_h + (at[42] * NC + 0) * VS, pk_h + (at[42] * NC + 1) * VS, pk_h + (at[42] * NC + 2) * VS, pk_h + (at[43] * NC + 0) * VS, pk_h + (at[43] * NC + 1) * VS, pk_h + (at[43] * NC + 2) * VS, pk_h + (at[44] * NC + 0) * VS, pk_h + (at[44] * NC + 1) * VS, pk_h + (at[44] * NC + 2) * VS, pk_h + (at[45] * NC + 0) * VS, pk_h + (at[45] * NC + 1) * VS, pk_h + (at[45] * NC + 2) * VS, pk_h + (at[46] * NC + 0) * VS, pk_h + (at[46] * NC + 1) * VS, pk_h + (at[46] * NC + 2) * VS, pk_h + (at[47] * NC + 0) * VS, pk_h + (at[47] * NC + 1) * VS, pk_h + (at[47] * NC + 2) * VS, pk_h + (at[48] * NC + 0) * VS, pk_h + (at[48] * NC + 1) * VS, pk_h + (at[48] * NC + 2) * VS, pk_h + (at[49] * NC + 0) * VS, pk_h + (at[49] * NC + 1) * VS, pk_h + (at[49] * NC + 2) * VS, pk_h + (at[50] * NC + 0) * VS, pk_h + (at[50] * NC + 1) * VS, pk_h + (at[50] * NC + 2) * VS, pk_h + (at[51] * NC + 0) * VS, pk_h + (at[51] * NC + 1) * VS, pk_h + (at[51] * NC + 2) * VS, pk_h + (at[52] * NC + 0) * VS, pk_h + (at[52] * NC + 1) * VS, pk_h + (at[52] * NC + 2) * VS, pk_h + (at[53] * NC + 0) * VS, pk_h + (at[53] * NC + 1) * VS, pk_h + (at[53] * NC + 2) * VS, pk_h + (at[54] * NC + 0) * VS, pk_h + (at[54] * NC + 1) * VS, pk_h + (at[54] * NC + 2) * VS, pk_h + (at[55] * NC + 0) * VS, pk_h + (at[55] * NC + 1) * VS, pk_h + (at[55] * NC + 2) * VS, pk_h + (at[56] * NC + 0) * VS, pk_h + (at[56] * NC + 1) * VS, pk_h + (at[56] * NC + 2) * VS, pk_h + (at[57] * NC + 0) * VS, pk_h + (at[57] * NC + 1) * VS, pk_h + (at[57] * NC + 2) * VS, pk_h + (at[58] * NC + 0) * VS, pk_h + (at[58] * NC + 1) * VS, pk_h + (at[58] * NC + 2) * VS, pk_h + (at[59] * NC + 0) * VS, pk_h + (at[59] * NC + 1) * VS, pk_h + (at[59] * NC + 2) * VS, pk_h + (at[60] * NC + 0) * VS, pk_h + (at[60] * NC + 1) * VS, pk_h + (at[60] * NC + 2) * VS, pk_h + (at[61] * NC + 0) * VS, pk_h + (at[61] * NC + 1) * VS, pk_h + (at[61] * NC + 2) * VS, pk_h + (at[62] * NC + 0) * VS, pk_h + (at[62] * NC + 1) * VS, pk_h + (at[62] * NC + 2) * VS, pk_h + (at[63] * NC + 0) * VS, pk_h + (at[63] * NC + 1) * VS, pk_h + (at[63] * NC + 2) * VS};
          modified_mooney_rivlin_d3_tensor_product_objective_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
        });
      });

      static constexpr int GRAIN = (int)sfem::codegen::ElementShare::GRAIN;
      for (int step = 0; step < nsteps; ++step) {
        s_t *const RSTR of_step = value + (ptrdiff_t)step * sfem::codegen::ElementShare::n_grains(nelements);
        for (int first = 0; first < n_filled; first += GRAIN) {
          s_t sum = 0;
          for (int lane = first; lane < MIN(first + GRAIN, n_filled); ++lane) sum += pk_value[step * VS + lane];
          of_step[(evb + first) / GRAIN] = sum;
        }
      }
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_objective_steps_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_adj4,
        const geom_t *const RSTR g_adj5,
        const geom_t *const RSTR g_adj6,
        const geom_t *const RSTR g_adj7,
        const geom_t *const RSTR g_adj8,
        const geom_t *const RSTR g_det0,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const int nsteps,
        const void *const RSTR steps,
        void *const RSTR value
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_objective_steps_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_objective_steps_macro_i_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const int nsteps,
    const s_t *const RSTR steps,
    s_t *const RSTR value
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)n_macro_nodes * VS);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    const int n_along = nsteps == 1 && steps[0] == s_t(0) ? 0 : VS;
    s_t *const RSTR pk_h = n_along ? sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)n_macro_nodes * VS) : pk_u;
    const s_t *const h_components[NC] = {hx, hy, hz};
    s_t *const RSTR pk_value = sfem::codegen::thread_scratch<s_t>(3, (size_t)nsteps * (size_t)1 * VS);

    const sfem::codegen::ElementShare share(0, nelements);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int d = 0; d < ND; ++d) {
          s_t *const RSTR to = pk_coordinates + (k * ND + d) * VS;
          #pragma omp simd
          for (int lane = 0; lane < VS; ++lane) {
            to[lane] = s_t(points[d][node[lane]]);
          }
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int lane = 0; lane < n_along; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * h_stride;
          for (int d = 0; d < NC; ++d) pk_h[(k * NC + d) * VS + lane] = h_components[d][at];
        }
      }
      for (int k = 0; k < nsteps * VS; ++k) pk_value[k] = s_t(0);

      Lattice::shapes(level, [&](const auto shape) {
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS, pk_h + (at[4] * NC + 0) * VS, pk_h + (at[4] * NC + 1) * VS, pk_h + (at[4] * NC + 2) * VS, pk_h + (at[5] * NC + 0) * VS, pk_h + (at[5] * NC + 1) * VS, pk_h + (at[5] * NC + 2) * VS, pk_h + (at[6] * NC + 0) * VS, pk_h + (at[6] * NC + 1) * VS, pk_h + (at[6] * NC + 2) * VS, pk_h + (at[7] * NC + 0) * VS, pk_h + (at[7] * NC + 1) * VS, pk_h + (at[7] * NC + 2) * VS, pk_h + (at[8] * NC + 0) * VS, pk_h + (at[8] * NC + 1) * VS, pk_h + (at[8] * NC + 2) * VS, pk_h + (at[9] * NC + 0) * VS, pk_h + (at[9] * NC + 1) * VS, pk_h + (at[9] * NC + 2) * VS, pk_h + (at[10] * NC + 0) * VS, pk_h + (at[10] * NC + 1) * VS, pk_h + (at[10] * NC + 2) * VS, pk_h + (at[11] * NC + 0) * VS, pk_h + (at[11] * NC + 1) * VS, pk_h + (at[11] * NC + 2) * VS, pk_h + (at[12] * NC + 0) * VS, pk_h + (at[12] * NC + 1) * VS, pk_h + (at[12] * NC + 2) * VS, pk_h + (at[13] * NC + 0) * VS, pk_h + (at[13] * NC + 1) * VS, pk_h + (at[13] * NC + 2) * VS, pk_h + (at[14] * NC + 0) * VS, pk_h + (at[14] * NC + 1) * VS, pk_h + (at[14] * NC + 2) * VS, pk_h + (at[15] * NC + 0) * VS, pk_h + (at[15] * NC + 1) * VS, pk_h + (at[15] * NC + 2) * VS, pk_h + (at[16] * NC + 0) * VS, pk_h + (at[16] * NC + 1) * VS, pk_h + (at[16] * NC + 2) * VS, pk_h + (at[17] * NC + 0) * VS, pk_h + (at[17] * NC + 1) * VS, pk_h + (at[17] * NC + 2) * VS, pk_h + (at[18] * NC + 0) * VS, pk_h + (at[18] * NC + 1) * VS, pk_h + (at[18] * NC + 2) * VS, pk_h + (at[19] * NC + 0) * VS, pk_h + (at[19] * NC + 1) * VS, pk_h + (at[19] * NC + 2) * VS, pk_h + (at[20] * NC + 0) * VS, pk_h + (at[20] * NC + 1) * VS, pk_h + (at[20] * NC + 2) * VS, pk_h + (at[21] * NC + 0) * VS, pk_h + (at[21] * NC + 1) * VS, pk_h + (at[21] * NC + 2) * VS, pk_h + (at[22] * NC + 0) * VS, pk_h + (at[22] * NC + 1) * VS, pk_h + (at[22] * NC + 2) * VS, pk_h + (at[23] * NC + 0) * VS, pk_h + (at[23] * NC + 1) * VS, pk_h + (at[23] * NC + 2) * VS, pk_h + (at[24] * NC + 0) * VS, pk_h + (at[24] * NC + 1) * VS, pk_h + (at[24] * NC + 2) * VS, pk_h + (at[25] * NC + 0) * VS, pk_h + (at[25] * NC + 1) * VS, pk_h + (at[25] * NC + 2) * VS, pk_h + (at[26] * NC + 0) * VS, pk_h + (at[26] * NC + 1) * VS, pk_h + (at[26] * NC + 2) * VS, pk_h + (at[27] * NC + 0) * VS, pk_h + (at[27] * NC + 1) * VS, pk_h + (at[27] * NC + 2) * VS, pk_h + (at[28] * NC + 0) * VS, pk_h + (at[28] * NC + 1) * VS, pk_h + (at[28] * NC + 2) * VS, pk_h + (at[29] * NC + 0) * VS, pk_h + (at[29] * NC + 1) * VS, pk_h + (at[29] * NC + 2) * VS, pk_h + (at[30] * NC + 0) * VS, pk_h + (at[30] * NC + 1) * VS, pk_h + (at[30] * NC + 2) * VS, pk_h + (at[31] * NC + 0) * VS, pk_h + (at[31] * NC + 1) * VS, pk_h + (at[31] * NC + 2) * VS, pk_h + (at[32] * NC + 0) * VS, pk_h + (at[32] * NC + 1) * VS, pk_h + (at[32] * NC + 2) * VS, pk_h + (at[33] * NC + 0) * VS, pk_h + (at[33] * NC + 1) * VS, pk_h + (at[33] * NC + 2) * VS, pk_h + (at[34] * NC + 0) * VS, pk_h + (at[34] * NC + 1) * VS, pk_h + (at[34] * NC + 2) * VS, pk_h + (at[35] * NC + 0) * VS, pk_h + (at[35] * NC + 1) * VS, pk_h + (at[35] * NC + 2) * VS, pk_h + (at[36] * NC + 0) * VS, pk_h + (at[36] * NC + 1) * VS, pk_h + (at[36] * NC + 2) * VS, pk_h + (at[37] * NC + 0) * VS, pk_h + (at[37] * NC + 1) * VS, pk_h + (at[37] * NC + 2) * VS, pk_h + (at[38] * NC + 0) * VS, pk_h + (at[38] * NC + 1) * VS, pk_h + (at[38] * NC + 2) * VS, pk_h + (at[39] * NC + 0) * VS, pk_h + (at[39] * NC + 1) * VS, pk_h + (at[39] * NC + 2) * VS, pk_h + (at[40] * NC + 0) * VS, pk_h + (at[40] * NC + 1) * VS, pk_h + (at[40] * NC + 2) * VS, pk_h + (at[41] * NC + 0) * VS, pk_h + (at[41] * NC + 1) * VS, pk_h + (at[41] * NC + 2) * VS, pk_h + (at[42] * NC + 0) * VS, pk_h + (at[42] * NC + 1) * VS, pk_h + (at[42] * NC + 2) * VS, pk_h + (at[43] * NC + 0) * VS, pk_h + (at[43] * NC + 1) * VS, pk_h + (at[43] * NC + 2) * VS, pk_h + (at[44] * NC + 0) * VS, pk_h + (at[44] * NC + 1) * VS, pk_h + (at[44] * NC + 2) * VS, pk_h + (at[45] * NC + 0) * VS, pk_h + (at[45] * NC + 1) * VS, pk_h + (at[45] * NC + 2) * VS, pk_h + (at[46] * NC + 0) * VS, pk_h + (at[46] * NC + 1) * VS, pk_h + (at[46] * NC + 2) * VS, pk_h + (at[47] * NC + 0) * VS, pk_h + (at[47] * NC + 1) * VS, pk_h + (at[47] * NC + 2) * VS, pk_h + (at[48] * NC + 0) * VS, pk_h + (at[48] * NC + 1) * VS, pk_h + (at[48] * NC + 2) * VS, pk_h + (at[49] * NC + 0) * VS, pk_h + (at[49] * NC + 1) * VS, pk_h + (at[49] * NC + 2) * VS, pk_h + (at[50] * NC + 0) * VS, pk_h + (at[50] * NC + 1) * VS, pk_h + (at[50] * NC + 2) * VS, pk_h + (at[51] * NC + 0) * VS, pk_h + (at[51] * NC + 1) * VS, pk_h + (at[51] * NC + 2) * VS, pk_h + (at[52] * NC + 0) * VS, pk_h + (at[52] * NC + 1) * VS, pk_h + (at[52] * NC + 2) * VS, pk_h + (at[53] * NC + 0) * VS, pk_h + (at[53] * NC + 1) * VS, pk_h + (at[53] * NC + 2) * VS, pk_h + (at[54] * NC + 0) * VS, pk_h + (at[54] * NC + 1) * VS, pk_h + (at[54] * NC + 2) * VS, pk_h + (at[55] * NC + 0) * VS, pk_h + (at[55] * NC + 1) * VS, pk_h + (at[55] * NC + 2) * VS, pk_h + (at[56] * NC + 0) * VS, pk_h + (at[56] * NC + 1) * VS, pk_h + (at[56] * NC + 2) * VS, pk_h + (at[57] * NC + 0) * VS, pk_h + (at[57] * NC + 1) * VS, pk_h + (at[57] * NC + 2) * VS, pk_h + (at[58] * NC + 0) * VS, pk_h + (at[58] * NC + 1) * VS, pk_h + (at[58] * NC + 2) * VS, pk_h + (at[59] * NC + 0) * VS, pk_h + (at[59] * NC + 1) * VS, pk_h + (at[59] * NC + 2) * VS, pk_h + (at[60] * NC + 0) * VS, pk_h + (at[60] * NC + 1) * VS, pk_h + (at[60] * NC + 2) * VS, pk_h + (at[61] * NC + 0) * VS, pk_h + (at[61] * NC + 1) * VS, pk_h + (at[61] * NC + 2) * VS, pk_h + (at[62] * NC + 0) * VS, pk_h + (at[62] * NC + 1) * VS, pk_h + (at[62] * NC + 2) * VS, pk_h + (at[63] * NC + 0) * VS, pk_h + (at[63] * NC + 1) * VS, pk_h + (at[63] * NC + 2) * VS};
          s_t bcoordinate_data[NS * ND][VS];
          s_t badj0[NQ * VS];
          s_t badj1[NQ * VS];
          s_t badj2[NQ * VS];
          s_t badj3[NQ * VS];
          s_t badj4[NQ * VS];
          s_t badj5[NQ * VS];
          s_t badj6[NQ * VS];
          s_t badj7[NQ * VS];
          s_t badj8[NQ * VS];
          s_t bdet0[NQ * VS];
          for (int shape_node = 0; shape_node < NS; ++shape_node) {
            for (int d = 0; d < ND; ++d) {
              const s_t *const RSTR from = pk_coordinates + (at[shape_node] * ND + d) * VS;
              s_t *const RSTR to = bcoordinate_data[shape_node * ND + d];
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] = from[lane];
              }
            }
          }
      s_t coordinate_grad_ref[ND * NQ * ND * VS];
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
          coordinate_grad_ref + 0);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
          coordinate_grad_ref + NQ * ND * VS);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
          coordinate_grad_ref + 2 * NQ * ND * VS);

      s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
      geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
          ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
          modified_mooney_rivlin_d3_tensor_product_objective_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
        });
      });

      static constexpr int GRAIN = (int)sfem::codegen::ElementShare::GRAIN;
      for (int step = 0; step < nsteps; ++step) {
        s_t *const RSTR of_step = value + (ptrdiff_t)step * sfem::codegen::ElementShare::n_grains(nelements);
        for (int first = 0; first < n_filled; first += GRAIN) {
          s_t sum = 0;
          for (int lane = first; lane < MIN(first + GRAIN, n_filled); ++lane) sum += pk_value[step * VS + lane];
          of_step[(evb + first) / GRAIN] = sum;
        }
      }
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_objective_steps_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const int nsteps,
        const void *const RSTR steps,
        void *const RSTR value
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_objective_steps_macro_i_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_objective_steps_macro_i_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_objective_steps_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_proteus_hex64_gradient_soa_diagnostics_data = {
  "modified_mooney_rivlin_proteus_hex64_gradient_soa",
  "PROTEUS_HEX64",
  3,
  125,
  64,
  16,
  5,
  10,
  40,
  5,
  3,
  192,
  0,
  0,
  0,
  192,
  192,
  {21760, 24768, 128, 0, 64, 0, 64, 0},
  {49404, 57810, 250, 0, 125, 0, 125, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *modified_mooney_rivlin_proteus_hex64_gradient_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_proteus_hex64_gradient_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_gradient_packed_a_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_shared = n_shared_nodes[pack];
      const ptrdiff_t n_not_shared = n_contiguous - n_shared;
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const s_t *const u_components[NC] = {ux, uy, uz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

        s_t badj0_data[VS];
        const s_t *const badj0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj0 + evb, badj0_data, std::is_same<geom_t, s_t>());
        s_t badj1_data[VS];
        const s_t *const badj1 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj1 + evb, badj1_data, std::is_same<geom_t, s_t>());
        s_t badj2_data[VS];
        const s_t *const badj2 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj2 + evb, badj2_data, std::is_same<geom_t, s_t>());
        s_t badj3_data[VS];
        const s_t *const badj3 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj3 + evb, badj3_data, std::is_same<geom_t, s_t>());
        s_t badj4_data[VS];
        const s_t *const badj4 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj4 + evb, badj4_data, std::is_same<geom_t, s_t>());
        s_t badj5_data[VS];
        const s_t *const badj5 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj5 + evb, badj5_data, std::is_same<geom_t, s_t>());
        s_t badj6_data[VS];
        const s_t *const badj6 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj6 + evb, badj6_data, std::is_same<geom_t, s_t>());
        s_t badj7_data[VS];
        const s_t *const badj7 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj7 + evb, badj7_data, std::is_same<geom_t, s_t>());
        s_t badj8_data[VS];
        const s_t *const badj8 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj8 + evb, badj8_data, std::is_same<geom_t, s_t>());
        s_t bdet0_data[VS];
        const s_t *const bdet0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_det0 + evb, bdet0_data, std::is_same<geom_t, s_t>());

        modified_mooney_rivlin_d3_tensor_product_gradient_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        for (ptrdiff_t k = 0; k < n_not_shared; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {
#pragma omp atomic update
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
#pragma omp atomic update
          global_out[ghosts[k] * out_stride] += pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_gradient_packed_a_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_gradient_packed_a_msoa", -1, (int)scalar_bytes);
}

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_a_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    s_t *const RSTR ghost_buf,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const ptrdiff_t ghost_off = ghost_ptr[pack];
      const s_t *const u_components[NC] = {ux, uy, uz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

        s_t badj0_data[VS];
        const s_t *const badj0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj0 + evb, badj0_data, std::is_same<geom_t, s_t>());
        s_t badj1_data[VS];
        const s_t *const badj1 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj1 + evb, badj1_data, std::is_same<geom_t, s_t>());
        s_t badj2_data[VS];
        const s_t *const badj2 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj2 + evb, badj2_data, std::is_same<geom_t, s_t>());
        s_t badj3_data[VS];
        const s_t *const badj3 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj3 + evb, badj3_data, std::is_same<geom_t, s_t>());
        s_t badj4_data[VS];
        const s_t *const badj4 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj4 + evb, badj4_data, std::is_same<geom_t, s_t>());
        s_t badj5_data[VS];
        const s_t *const badj5 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj5 + evb, badj5_data, std::is_same<geom_t, s_t>());
        s_t badj6_data[VS];
        const s_t *const badj6 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj6 + evb, badj6_data, std::is_same<geom_t, s_t>());
        s_t badj7_data[VS];
        const s_t *const badj7 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj7 + evb, badj7_data, std::is_same<geom_t, s_t>());
        s_t badj8_data[VS];
        const s_t *const badj8 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj8 + evb, badj8_data, std::is_same<geom_t, s_t>());
        s_t bdet0_data[VS];
        const s_t *const bdet0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_det0 + evb, bdet0_data, std::is_same<geom_t, s_t>());

        modified_mooney_rivlin_d3_tensor_product_gradient_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          ghost_component[ghost_off + k] = pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }

  s_t *const out_components[NC] = {outx, outy, outz};
#pragma omp parallel for schedule(static)
  for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {
    const idx_t dest = ghost_reduce_dest[row];
    const ptrdiff_t begin = ghost_reduce_ptr[row];
    const ptrdiff_t end = ghost_reduce_ptr[row + 1];
    for (int d = 0; d < NC; ++d) {
      const s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
      s_t sum = s_t(0);
      for (ptrdiff_t j = begin; j < end; ++j) {
        sum += ghost_component[ghost_reduce_idx[j]];
      }
      out_components[d][dest * out_stride] += sum;
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_a_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    void *const RSTR ghost_buf,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_a_msoa", -1, (int)scalar_bytes);
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_gradient_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NC] = {outx, outy, outz};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int i = 0; i < NC * VS; ++i) pk_out[k * NC * VS + i] = s_t(0);
      }

      s_t of_macro[10][VS];
      for (int k = 0; k < 10; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_jacs[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[10][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR badj0 = of_shape[0];
        const s_t *const RSTR badj1 = of_shape[1];
        const s_t *const RSTR badj2 = of_shape[2];
        const s_t *const RSTR badj3 = of_shape[3];
        const s_t *const RSTR badj4 = of_shape[4];
        const s_t *const RSTR badj5 = of_shape[5];
        const s_t *const RSTR badj6 = of_shape[6];
        const s_t *const RSTR badj7 = of_shape[7];
        const s_t *const RSTR badj8 = of_shape[8];
        const s_t *const RSTR bdet0 = of_shape[9];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS, pk_out + (at[4] * NC + 0) * VS, pk_out + (at[4] * NC + 1) * VS, pk_out + (at[4] * NC + 2) * VS, pk_out + (at[5] * NC + 0) * VS, pk_out + (at[5] * NC + 1) * VS, pk_out + (at[5] * NC + 2) * VS, pk_out + (at[6] * NC + 0) * VS, pk_out + (at[6] * NC + 1) * VS, pk_out + (at[6] * NC + 2) * VS, pk_out + (at[7] * NC + 0) * VS, pk_out + (at[7] * NC + 1) * VS, pk_out + (at[7] * NC + 2) * VS, pk_out + (at[8] * NC + 0) * VS, pk_out + (at[8] * NC + 1) * VS, pk_out + (at[8] * NC + 2) * VS, pk_out + (at[9] * NC + 0) * VS, pk_out + (at[9] * NC + 1) * VS, pk_out + (at[9] * NC + 2) * VS, pk_out + (at[10] * NC + 0) * VS, pk_out + (at[10] * NC + 1) * VS, pk_out + (at[10] * NC + 2) * VS, pk_out + (at[11] * NC + 0) * VS, pk_out + (at[11] * NC + 1) * VS, pk_out + (at[11] * NC + 2) * VS, pk_out + (at[12] * NC + 0) * VS, pk_out + (at[12] * NC + 1) * VS, pk_out + (at[12] * NC + 2) * VS, pk_out + (at[13] * NC + 0) * VS, pk_out + (at[13] * NC + 1) * VS, pk_out + (at[13] * NC + 2) * VS, pk_out + (at[14] * NC + 0) * VS, pk_out + (at[14] * NC + 1) * VS, pk_out + (at[14] * NC + 2) * VS, pk_out + (at[15] * NC + 0) * VS, pk_out + (at[15] * NC + 1) * VS, pk_out + (at[15] * NC + 2) * VS, pk_out + (at[16] * NC + 0) * VS, pk_out + (at[16] * NC + 1) * VS, pk_out + (at[16] * NC + 2) * VS, pk_out + (at[17] * NC + 0) * VS, pk_out + (at[17] * NC + 1) * VS, pk_out + (at[17] * NC + 2) * VS, pk_out + (at[18] * NC + 0) * VS, pk_out + (at[18] * NC + 1) * VS, pk_out + (at[18] * NC + 2) * VS, pk_out + (at[19] * NC + 0) * VS, pk_out + (at[19] * NC + 1) * VS, pk_out + (at[19] * NC + 2) * VS, pk_out + (at[20] * NC + 0) * VS, pk_out + (at[20] * NC + 1) * VS, pk_out + (at[20] * NC + 2) * VS, pk_out + (at[21] * NC + 0) * VS, pk_out + (at[21] * NC + 1) * VS, pk_out + (at[21] * NC + 2) * VS, pk_out + (at[22] * NC + 0) * VS, pk_out + (at[22] * NC + 1) * VS, pk_out + (at[22] * NC + 2) * VS, pk_out + (at[23] * NC + 0) * VS, pk_out + (at[23] * NC + 1) * VS, pk_out + (at[23] * NC + 2) * VS, pk_out + (at[24] * NC + 0) * VS, pk_out + (at[24] * NC + 1) * VS, pk_out + (at[24] * NC + 2) * VS, pk_out + (at[25] * NC + 0) * VS, pk_out + (at[25] * NC + 1) * VS, pk_out + (at[25] * NC + 2) * VS, pk_out + (at[26] * NC + 0) * VS, pk_out + (at[26] * NC + 1) * VS, pk_out + (at[26] * NC + 2) * VS, pk_out + (at[27] * NC + 0) * VS, pk_out + (at[27] * NC + 1) * VS, pk_out + (at[27] * NC + 2) * VS, pk_out + (at[28] * NC + 0) * VS, pk_out + (at[28] * NC + 1) * VS, pk_out + (at[28] * NC + 2) * VS, pk_out + (at[29] * NC + 0) * VS, pk_out + (at[29] * NC + 1) * VS, pk_out + (at[29] * NC + 2) * VS, pk_out + (at[30] * NC + 0) * VS, pk_out + (at[30] * NC + 1) * VS, pk_out + (at[30] * NC + 2) * VS, pk_out + (at[31] * NC + 0) * VS, pk_out + (at[31] * NC + 1) * VS, pk_out + (at[31] * NC + 2) * VS, pk_out + (at[32] * NC + 0) * VS, pk_out + (at[32] * NC + 1) * VS, pk_out + (at[32] * NC + 2) * VS, pk_out + (at[33] * NC + 0) * VS, pk_out + (at[33] * NC + 1) * VS, pk_out + (at[33] * NC + 2) * VS, pk_out + (at[34] * NC + 0) * VS, pk_out + (at[34] * NC + 1) * VS, pk_out + (at[34] * NC + 2) * VS, pk_out + (at[35] * NC + 0) * VS, pk_out + (at[35] * NC + 1) * VS, pk_out + (at[35] * NC + 2) * VS, pk_out + (at[36] * NC + 0) * VS, pk_out + (at[36] * NC + 1) * VS, pk_out + (at[36] * NC + 2) * VS, pk_out + (at[37] * NC + 0) * VS, pk_out + (at[37] * NC + 1) * VS, pk_out + (at[37] * NC + 2) * VS, pk_out + (at[38] * NC + 0) * VS, pk_out + (at[38] * NC + 1) * VS, pk_out + (at[38] * NC + 2) * VS, pk_out + (at[39] * NC + 0) * VS, pk_out + (at[39] * NC + 1) * VS, pk_out + (at[39] * NC + 2) * VS, pk_out + (at[40] * NC + 0) * VS, pk_out + (at[40] * NC + 1) * VS, pk_out + (at[40] * NC + 2) * VS, pk_out + (at[41] * NC + 0) * VS, pk_out + (at[41] * NC + 1) * VS, pk_out + (at[41] * NC + 2) * VS, pk_out + (at[42] * NC + 0) * VS, pk_out + (at[42] * NC + 1) * VS, pk_out + (at[42] * NC + 2) * VS, pk_out + (at[43] * NC + 0) * VS, pk_out + (at[43] * NC + 1) * VS, pk_out + (at[43] * NC + 2) * VS, pk_out + (at[44] * NC + 0) * VS, pk_out + (at[44] * NC + 1) * VS, pk_out + (at[44] * NC + 2) * VS, pk_out + (at[45] * NC + 0) * VS, pk_out + (at[45] * NC + 1) * VS, pk_out + (at[45] * NC + 2) * VS, pk_out + (at[46] * NC + 0) * VS, pk_out + (at[46] * NC + 1) * VS, pk_out + (at[46] * NC + 2) * VS, pk_out + (at[47] * NC + 0) * VS, pk_out + (at[47] * NC + 1) * VS, pk_out + (at[47] * NC + 2) * VS, pk_out + (at[48] * NC + 0) * VS, pk_out + (at[48] * NC + 1) * VS, pk_out + (at[48] * NC + 2) * VS, pk_out + (at[49] * NC + 0) * VS, pk_out + (at[49] * NC + 1) * VS, pk_out + (at[49] * NC + 2) * VS, pk_out + (at[50] * NC + 0) * VS, pk_out + (at[50] * NC + 1) * VS, pk_out + (at[50] * NC + 2) * VS, pk_out + (at[51] * NC + 0) * VS, pk_out + (at[51] * NC + 1) * VS, pk_out + (at[51] * NC + 2) * VS, pk_out + (at[52] * NC + 0) * VS, pk_out + (at[52] * NC + 1) * VS, pk_out + (at[52] * NC + 2) * VS, pk_out + (at[53] * NC + 0) * VS, pk_out + (at[53] * NC + 1) * VS, pk_out + (at[53] * NC + 2) * VS, pk_out + (at[54] * NC + 0) * VS, pk_out + (at[54] * NC + 1) * VS, pk_out + (at[54] * NC + 2) * VS, pk_out + (at[55] * NC + 0) * VS, pk_out + (at[55] * NC + 1) * VS, pk_out + (at[55] * NC + 2) * VS, pk_out + (at[56] * NC + 0) * VS, pk_out + (at[56] * NC + 1) * VS, pk_out + (at[56] * NC + 2) * VS, pk_out + (at[57] * NC + 0) * VS, pk_out + (at[57] * NC + 1) * VS, pk_out + (at[57] * NC + 2) * VS, pk_out + (at[58] * NC + 0) * VS, pk_out + (at[58] * NC + 1) * VS, pk_out + (at[58] * NC + 2) * VS, pk_out + (at[59] * NC + 0) * VS, pk_out + (at[59] * NC + 1) * VS, pk_out + (at[59] * NC + 2) * VS, pk_out + (at[60] * NC + 0) * VS, pk_out + (at[60] * NC + 1) * VS, pk_out + (at[60] * NC + 2) * VS, pk_out + (at[61] * NC + 0) * VS, pk_out + (at[61] * NC + 1) * VS, pk_out + (at[61] * NC + 2) * VS, pk_out + (at[62] * NC + 0) * VS, pk_out + (at[62] * NC + 1) * VS, pk_out + (at[62] * NC + 2) * VS, pk_out + (at[63] * NC + 0) * VS, pk_out + (at[63] * NC + 1) * VS, pk_out + (at[63] * NC + 2) * VS};
          modified_mooney_rivlin_d3_tensor_product_gradient_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NC * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NC; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NC; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_gradient_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_adj4,
        const geom_t *const RSTR g_adj5,
        const geom_t *const RSTR g_adj6,
        const geom_t *const RSTR g_adj7,
        const geom_t *const RSTR g_adj8,
        const geom_t *const RSTR g_det0,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_gradient_packed_i_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

#pragma omp parallel
  {
    geom_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<geom_t>(0, (size_t)ND * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_shared = n_shared_nodes[pack];
      const ptrdiff_t n_not_shared = n_contiguous - n_shared;
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const geom_t *const coordinate_components[ND] = {x, y, z};
      for (int d = 0; d < ND; ++d) {
        geom_t *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;
        const geom_t *const RSTR coordinate_component = coordinate_components[d];
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          pk_coordinate[k] = coordinate_component[owned_nodes_ptr[pack] + k];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          pk_coordinate[n_contiguous + k] = coordinate_component[ghosts[k]];
        }
      }
      const s_t *const u_components[NC] = {ux, uy, uz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        s_t bcoordinate_data[NS * ND][VS];
        s_t badj0[NQ * VS];
        s_t badj1[NQ * VS];
        s_t badj2[NQ * VS];
        s_t badj3[NQ * VS];
        s_t badj4[NQ * VS];
        s_t badj5[NQ * VS];
        s_t badj6[NQ * VS];
        s_t badj7[NQ * VS];
        s_t badj8[NQ * VS];
        s_t bdet0[NQ * VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < ND; ++d) {
            s_t *const RSTR bcoordinate_row = bcoordinate_data[shape * ND + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bcoordinate_row[lane] = pk_coordinates[d * max_nodes_per_pack + packed_node];
            }
          }
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

    s_t coordinate_grad_ref[ND * NQ * ND * VS];
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND * VS);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
        coordinate_grad_ref + 2 * NQ * ND * VS);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
        ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

        modified_mooney_rivlin_d3_tensor_product_gradient_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        for (ptrdiff_t k = 0; k < n_not_shared; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {
#pragma omp atomic update
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
#pragma omp atomic update
          global_out[ghosts[k] * out_stride] += pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_gradient_packed_i_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_gradient_packed_i_msoa", -1, (int)scalar_bytes);
}

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_i_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    s_t *const RSTR ghost_buf,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

#pragma omp parallel
  {
    geom_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<geom_t>(0, (size_t)ND * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const ptrdiff_t ghost_off = ghost_ptr[pack];
      const geom_t *const coordinate_components[ND] = {x, y, z};
      for (int d = 0; d < ND; ++d) {
        geom_t *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;
        const geom_t *const RSTR coordinate_component = coordinate_components[d];
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          pk_coordinate[k] = coordinate_component[owned_nodes_ptr[pack] + k];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          pk_coordinate[n_contiguous + k] = coordinate_component[ghosts[k]];
        }
      }
      const s_t *const u_components[NC] = {ux, uy, uz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        s_t bcoordinate_data[NS * ND][VS];
        s_t badj0[NQ * VS];
        s_t badj1[NQ * VS];
        s_t badj2[NQ * VS];
        s_t badj3[NQ * VS];
        s_t badj4[NQ * VS];
        s_t badj5[NQ * VS];
        s_t badj6[NQ * VS];
        s_t badj7[NQ * VS];
        s_t badj8[NQ * VS];
        s_t bdet0[NQ * VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < ND; ++d) {
            s_t *const RSTR bcoordinate_row = bcoordinate_data[shape * ND + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bcoordinate_row[lane] = pk_coordinates[d * max_nodes_per_pack + packed_node];
            }
          }
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

    s_t coordinate_grad_ref[ND * NQ * ND * VS];
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND * VS);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
        coordinate_grad_ref + 2 * NQ * ND * VS);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
        ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

        modified_mooney_rivlin_d3_tensor_product_gradient_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          ghost_component[ghost_off + k] = pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }

  s_t *const out_components[NC] = {outx, outy, outz};
#pragma omp parallel for schedule(static)
  for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {
    const idx_t dest = ghost_reduce_dest[row];
    const ptrdiff_t begin = ghost_reduce_ptr[row];
    const ptrdiff_t end = ghost_reduce_ptr[row + 1];
    for (int d = 0; d < NC; ++d) {
      const s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
      s_t sum = s_t(0);
      for (ptrdiff_t j = begin; j < end; ++j) {
        sum += ghost_component[ghost_reduce_idx[j]];
      }
      out_components[d][dest * out_stride] += sum;
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_i_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    void *const RSTR ghost_buf,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_gradient_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_gradient_macro_i_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)n_macro_nodes * VS);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NC] = {outx, outy, outz};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int d = 0; d < ND; ++d) {
          s_t *const RSTR to = pk_coordinates + (k * ND + d) * VS;
          #pragma omp simd
          for (int lane = 0; lane < VS; ++lane) {
            to[lane] = s_t(points[d][node[lane]]);
          }
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int i = 0; i < NC * VS; ++i) pk_out[k * NC * VS + i] = s_t(0);
      }

      Lattice::shapes(level, [&](const auto shape) {
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS, pk_out + (at[4] * NC + 0) * VS, pk_out + (at[4] * NC + 1) * VS, pk_out + (at[4] * NC + 2) * VS, pk_out + (at[5] * NC + 0) * VS, pk_out + (at[5] * NC + 1) * VS, pk_out + (at[5] * NC + 2) * VS, pk_out + (at[6] * NC + 0) * VS, pk_out + (at[6] * NC + 1) * VS, pk_out + (at[6] * NC + 2) * VS, pk_out + (at[7] * NC + 0) * VS, pk_out + (at[7] * NC + 1) * VS, pk_out + (at[7] * NC + 2) * VS, pk_out + (at[8] * NC + 0) * VS, pk_out + (at[8] * NC + 1) * VS, pk_out + (at[8] * NC + 2) * VS, pk_out + (at[9] * NC + 0) * VS, pk_out + (at[9] * NC + 1) * VS, pk_out + (at[9] * NC + 2) * VS, pk_out + (at[10] * NC + 0) * VS, pk_out + (at[10] * NC + 1) * VS, pk_out + (at[10] * NC + 2) * VS, pk_out + (at[11] * NC + 0) * VS, pk_out + (at[11] * NC + 1) * VS, pk_out + (at[11] * NC + 2) * VS, pk_out + (at[12] * NC + 0) * VS, pk_out + (at[12] * NC + 1) * VS, pk_out + (at[12] * NC + 2) * VS, pk_out + (at[13] * NC + 0) * VS, pk_out + (at[13] * NC + 1) * VS, pk_out + (at[13] * NC + 2) * VS, pk_out + (at[14] * NC + 0) * VS, pk_out + (at[14] * NC + 1) * VS, pk_out + (at[14] * NC + 2) * VS, pk_out + (at[15] * NC + 0) * VS, pk_out + (at[15] * NC + 1) * VS, pk_out + (at[15] * NC + 2) * VS, pk_out + (at[16] * NC + 0) * VS, pk_out + (at[16] * NC + 1) * VS, pk_out + (at[16] * NC + 2) * VS, pk_out + (at[17] * NC + 0) * VS, pk_out + (at[17] * NC + 1) * VS, pk_out + (at[17] * NC + 2) * VS, pk_out + (at[18] * NC + 0) * VS, pk_out + (at[18] * NC + 1) * VS, pk_out + (at[18] * NC + 2) * VS, pk_out + (at[19] * NC + 0) * VS, pk_out + (at[19] * NC + 1) * VS, pk_out + (at[19] * NC + 2) * VS, pk_out + (at[20] * NC + 0) * VS, pk_out + (at[20] * NC + 1) * VS, pk_out + (at[20] * NC + 2) * VS, pk_out + (at[21] * NC + 0) * VS, pk_out + (at[21] * NC + 1) * VS, pk_out + (at[21] * NC + 2) * VS, pk_out + (at[22] * NC + 0) * VS, pk_out + (at[22] * NC + 1) * VS, pk_out + (at[22] * NC + 2) * VS, pk_out + (at[23] * NC + 0) * VS, pk_out + (at[23] * NC + 1) * VS, pk_out + (at[23] * NC + 2) * VS, pk_out + (at[24] * NC + 0) * VS, pk_out + (at[24] * NC + 1) * VS, pk_out + (at[24] * NC + 2) * VS, pk_out + (at[25] * NC + 0) * VS, pk_out + (at[25] * NC + 1) * VS, pk_out + (at[25] * NC + 2) * VS, pk_out + (at[26] * NC + 0) * VS, pk_out + (at[26] * NC + 1) * VS, pk_out + (at[26] * NC + 2) * VS, pk_out + (at[27] * NC + 0) * VS, pk_out + (at[27] * NC + 1) * VS, pk_out + (at[27] * NC + 2) * VS, pk_out + (at[28] * NC + 0) * VS, pk_out + (at[28] * NC + 1) * VS, pk_out + (at[28] * NC + 2) * VS, pk_out + (at[29] * NC + 0) * VS, pk_out + (at[29] * NC + 1) * VS, pk_out + (at[29] * NC + 2) * VS, pk_out + (at[30] * NC + 0) * VS, pk_out + (at[30] * NC + 1) * VS, pk_out + (at[30] * NC + 2) * VS, pk_out + (at[31] * NC + 0) * VS, pk_out + (at[31] * NC + 1) * VS, pk_out + (at[31] * NC + 2) * VS, pk_out + (at[32] * NC + 0) * VS, pk_out + (at[32] * NC + 1) * VS, pk_out + (at[32] * NC + 2) * VS, pk_out + (at[33] * NC + 0) * VS, pk_out + (at[33] * NC + 1) * VS, pk_out + (at[33] * NC + 2) * VS, pk_out + (at[34] * NC + 0) * VS, pk_out + (at[34] * NC + 1) * VS, pk_out + (at[34] * NC + 2) * VS, pk_out + (at[35] * NC + 0) * VS, pk_out + (at[35] * NC + 1) * VS, pk_out + (at[35] * NC + 2) * VS, pk_out + (at[36] * NC + 0) * VS, pk_out + (at[36] * NC + 1) * VS, pk_out + (at[36] * NC + 2) * VS, pk_out + (at[37] * NC + 0) * VS, pk_out + (at[37] * NC + 1) * VS, pk_out + (at[37] * NC + 2) * VS, pk_out + (at[38] * NC + 0) * VS, pk_out + (at[38] * NC + 1) * VS, pk_out + (at[38] * NC + 2) * VS, pk_out + (at[39] * NC + 0) * VS, pk_out + (at[39] * NC + 1) * VS, pk_out + (at[39] * NC + 2) * VS, pk_out + (at[40] * NC + 0) * VS, pk_out + (at[40] * NC + 1) * VS, pk_out + (at[40] * NC + 2) * VS, pk_out + (at[41] * NC + 0) * VS, pk_out + (at[41] * NC + 1) * VS, pk_out + (at[41] * NC + 2) * VS, pk_out + (at[42] * NC + 0) * VS, pk_out + (at[42] * NC + 1) * VS, pk_out + (at[42] * NC + 2) * VS, pk_out + (at[43] * NC + 0) * VS, pk_out + (at[43] * NC + 1) * VS, pk_out + (at[43] * NC + 2) * VS, pk_out + (at[44] * NC + 0) * VS, pk_out + (at[44] * NC + 1) * VS, pk_out + (at[44] * NC + 2) * VS, pk_out + (at[45] * NC + 0) * VS, pk_out + (at[45] * NC + 1) * VS, pk_out + (at[45] * NC + 2) * VS, pk_out + (at[46] * NC + 0) * VS, pk_out + (at[46] * NC + 1) * VS, pk_out + (at[46] * NC + 2) * VS, pk_out + (at[47] * NC + 0) * VS, pk_out + (at[47] * NC + 1) * VS, pk_out + (at[47] * NC + 2) * VS, pk_out + (at[48] * NC + 0) * VS, pk_out + (at[48] * NC + 1) * VS, pk_out + (at[48] * NC + 2) * VS, pk_out + (at[49] * NC + 0) * VS, pk_out + (at[49] * NC + 1) * VS, pk_out + (at[49] * NC + 2) * VS, pk_out + (at[50] * NC + 0) * VS, pk_out + (at[50] * NC + 1) * VS, pk_out + (at[50] * NC + 2) * VS, pk_out + (at[51] * NC + 0) * VS, pk_out + (at[51] * NC + 1) * VS, pk_out + (at[51] * NC + 2) * VS, pk_out + (at[52] * NC + 0) * VS, pk_out + (at[52] * NC + 1) * VS, pk_out + (at[52] * NC + 2) * VS, pk_out + (at[53] * NC + 0) * VS, pk_out + (at[53] * NC + 1) * VS, pk_out + (at[53] * NC + 2) * VS, pk_out + (at[54] * NC + 0) * VS, pk_out + (at[54] * NC + 1) * VS, pk_out + (at[54] * NC + 2) * VS, pk_out + (at[55] * NC + 0) * VS, pk_out + (at[55] * NC + 1) * VS, pk_out + (at[55] * NC + 2) * VS, pk_out + (at[56] * NC + 0) * VS, pk_out + (at[56] * NC + 1) * VS, pk_out + (at[56] * NC + 2) * VS, pk_out + (at[57] * NC + 0) * VS, pk_out + (at[57] * NC + 1) * VS, pk_out + (at[57] * NC + 2) * VS, pk_out + (at[58] * NC + 0) * VS, pk_out + (at[58] * NC + 1) * VS, pk_out + (at[58] * NC + 2) * VS, pk_out + (at[59] * NC + 0) * VS, pk_out + (at[59] * NC + 1) * VS, pk_out + (at[59] * NC + 2) * VS, pk_out + (at[60] * NC + 0) * VS, pk_out + (at[60] * NC + 1) * VS, pk_out + (at[60] * NC + 2) * VS, pk_out + (at[61] * NC + 0) * VS, pk_out + (at[61] * NC + 1) * VS, pk_out + (at[61] * NC + 2) * VS, pk_out + (at[62] * NC + 0) * VS, pk_out + (at[62] * NC + 1) * VS, pk_out + (at[62] * NC + 2) * VS, pk_out + (at[63] * NC + 0) * VS, pk_out + (at[63] * NC + 1) * VS, pk_out + (at[63] * NC + 2) * VS};
          s_t bcoordinate_data[NS * ND][VS];
          s_t badj0[NQ * VS];
          s_t badj1[NQ * VS];
          s_t badj2[NQ * VS];
          s_t badj3[NQ * VS];
          s_t badj4[NQ * VS];
          s_t badj5[NQ * VS];
          s_t badj6[NQ * VS];
          s_t badj7[NQ * VS];
          s_t badj8[NQ * VS];
          s_t bdet0[NQ * VS];
          for (int shape_node = 0; shape_node < NS; ++shape_node) {
            for (int d = 0; d < ND; ++d) {
              const s_t *const RSTR from = pk_coordinates + (at[shape_node] * ND + d) * VS;
              s_t *const RSTR to = bcoordinate_data[shape_node * ND + d];
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] = from[lane];
              }
            }
          }
      s_t coordinate_grad_ref[ND * NQ * ND * VS];
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
          coordinate_grad_ref + 0);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
          coordinate_grad_ref + NQ * ND * VS);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
          coordinate_grad_ref + 2 * NQ * ND * VS);

      s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
      geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
          ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
          modified_mooney_rivlin_d3_tensor_product_gradient_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NC * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NC; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NC; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_gradient_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_gradient_macro_i_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_gradient_macro_i_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_gradient_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_proteus_hex64_apply_soa_diagnostics_data = {
  "modified_mooney_rivlin_proteus_hex64_apply_soa",
  "PROTEUS_HEX64",
  3,
  125,
  64,
  16,
  5,
  10,
  40,
  5,
  3,
  192,
  192,
  0,
  0,
  192,
  192,
  {75840, 101120, 256, 0, 64, 0, 64, 0},
  {153049, 204955, 500, 0, 125, 0, 125, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *modified_mooney_rivlin_proteus_hex64_apply_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_proteus_hex64_apply_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_shared = n_shared_nodes[pack];
      const ptrdiff_t n_not_shared = n_contiguous - n_shared;
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const s_t *const u_components[NC] = {ux, uy, uz};
      const s_t *const h_components[NC] = {hx, hy, hz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        const s_t *const RSTR h_component = h_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
          pk_h_component[k] = h_component[node * h_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
          pk_h_component[n_contiguous + k] = h_component[node * h_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bh_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        const s_t *bh_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bh_streams[stream] = bh_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bh_row = bh_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bh_row[lane] = pk_h[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

        s_t badj0_data[VS];
        const s_t *const badj0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj0 + evb, badj0_data, std::is_same<geom_t, s_t>());
        s_t badj1_data[VS];
        const s_t *const badj1 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj1 + evb, badj1_data, std::is_same<geom_t, s_t>());
        s_t badj2_data[VS];
        const s_t *const badj2 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj2 + evb, badj2_data, std::is_same<geom_t, s_t>());
        s_t badj3_data[VS];
        const s_t *const badj3 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj3 + evb, badj3_data, std::is_same<geom_t, s_t>());
        s_t badj4_data[VS];
        const s_t *const badj4 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj4 + evb, badj4_data, std::is_same<geom_t, s_t>());
        s_t badj5_data[VS];
        const s_t *const badj5 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj5 + evb, badj5_data, std::is_same<geom_t, s_t>());
        s_t badj6_data[VS];
        const s_t *const badj6 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj6 + evb, badj6_data, std::is_same<geom_t, s_t>());
        s_t badj7_data[VS];
        const s_t *const badj7 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj7 + evb, badj7_data, std::is_same<geom_t, s_t>());
        s_t badj8_data[VS];
        const s_t *const badj8 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj8 + evb, badj8_data, std::is_same<geom_t, s_t>());
        s_t bdet0_data[VS];
        const s_t *const bdet0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_det0 + evb, bdet0_data, std::is_same<geom_t, s_t>());

        modified_mooney_rivlin_d3_tensor_product_apply_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        for (ptrdiff_t k = 0; k < n_not_shared; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {
#pragma omp atomic update
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
#pragma omp atomic update
          global_out[ghosts[k] * out_stride] += pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa_team(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_proteus_hex64_apply_packed_a_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    s_t *const RSTR ghost_buf,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const ptrdiff_t ghost_off = ghost_ptr[pack];
      const s_t *const u_components[NC] = {ux, uy, uz};
      const s_t *const h_components[NC] = {hx, hy, hz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        const s_t *const RSTR h_component = h_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
          pk_h_component[k] = h_component[node * h_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
          pk_h_component[n_contiguous + k] = h_component[node * h_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bh_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        const s_t *bh_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bh_streams[stream] = bh_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bh_row = bh_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bh_row[lane] = pk_h[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

        s_t badj0_data[VS];
        const s_t *const badj0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj0 + evb, badj0_data, std::is_same<geom_t, s_t>());
        s_t badj1_data[VS];
        const s_t *const badj1 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj1 + evb, badj1_data, std::is_same<geom_t, s_t>());
        s_t badj2_data[VS];
        const s_t *const badj2 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj2 + evb, badj2_data, std::is_same<geom_t, s_t>());
        s_t badj3_data[VS];
        const s_t *const badj3 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj3 + evb, badj3_data, std::is_same<geom_t, s_t>());
        s_t badj4_data[VS];
        const s_t *const badj4 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj4 + evb, badj4_data, std::is_same<geom_t, s_t>());
        s_t badj5_data[VS];
        const s_t *const badj5 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj5 + evb, badj5_data, std::is_same<geom_t, s_t>());
        s_t badj6_data[VS];
        const s_t *const badj6 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj6 + evb, badj6_data, std::is_same<geom_t, s_t>());
        s_t badj7_data[VS];
        const s_t *const badj7 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj7 + evb, badj7_data, std::is_same<geom_t, s_t>());
        s_t badj8_data[VS];
        const s_t *const badj8 = ageom_stream<s_t, geom_t, VS>(
            ne, g_adj8 + evb, badj8_data, std::is_same<geom_t, s_t>());
        s_t bdet0_data[VS];
        const s_t *const bdet0 = ageom_stream<s_t, geom_t, VS>(
            ne, g_det0 + evb, bdet0_data, std::is_same<geom_t, s_t>());

        modified_mooney_rivlin_d3_tensor_product_apply_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          ghost_component[ghost_off + k] = pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }

  s_t *const out_components[NC] = {outx, outy, outz};
#pragma omp for schedule(static)
  for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {
    const idx_t dest = ghost_reduce_dest[row];
    const ptrdiff_t begin = ghost_reduce_ptr[row];
    const ptrdiff_t end = ghost_reduce_ptr[row + 1];
    for (int d = 0; d < NC; ++d) {
      const s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
      s_t sum = s_t(0);
      for (ptrdiff_t j = begin; j < end; ++j) {
        sum += ghost_component[ghost_reduce_idx[j]];
      }
      out_components[d][dest * out_stride] += sum;
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa_team(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    void *const RSTR ghost_buf,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    void *const RSTR ghost_buf,
    const geom_t *const RSTR g_adj0,
    const geom_t *const RSTR g_adj1,
    const geom_t *const RSTR g_adj2,
    const geom_t *const RSTR g_adj3,
    const geom_t *const RSTR g_adj4,
    const geom_t *const RSTR g_adj5,
    const geom_t *const RSTR g_adj6,
    const geom_t *const RSTR g_adj7,
    const geom_t *const RSTR g_adj8,
    const geom_t *const RSTR g_det0,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_a_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_apply_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const h_components[NC] = {hx, hy, hz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NC] = {outx, outy, outz};

    const sfem::codegen::ElementShare share(element_begin, element_end, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * h_stride;
          for (int d = 0; d < NC; ++d) pk_h[(k * NC + d) * VS + lane] = h_components[d][at];
        }
        for (int i = 0; i < NC * VS; ++i) pk_out[k * NC * VS + i] = s_t(0);
      }

      s_t of_macro[10][VS];
      for (int k = 0; k < 10; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_jacs[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[10][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR badj0 = of_shape[0];
        const s_t *const RSTR badj1 = of_shape[1];
        const s_t *const RSTR badj2 = of_shape[2];
        const s_t *const RSTR badj3 = of_shape[3];
        const s_t *const RSTR badj4 = of_shape[4];
        const s_t *const RSTR badj5 = of_shape[5];
        const s_t *const RSTR badj6 = of_shape[6];
        const s_t *const RSTR badj7 = of_shape[7];
        const s_t *const RSTR badj8 = of_shape[8];
        const s_t *const RSTR bdet0 = of_shape[9];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS, pk_h + (at[4] * NC + 0) * VS, pk_h + (at[4] * NC + 1) * VS, pk_h + (at[4] * NC + 2) * VS, pk_h + (at[5] * NC + 0) * VS, pk_h + (at[5] * NC + 1) * VS, pk_h + (at[5] * NC + 2) * VS, pk_h + (at[6] * NC + 0) * VS, pk_h + (at[6] * NC + 1) * VS, pk_h + (at[6] * NC + 2) * VS, pk_h + (at[7] * NC + 0) * VS, pk_h + (at[7] * NC + 1) * VS, pk_h + (at[7] * NC + 2) * VS, pk_h + (at[8] * NC + 0) * VS, pk_h + (at[8] * NC + 1) * VS, pk_h + (at[8] * NC + 2) * VS, pk_h + (at[9] * NC + 0) * VS, pk_h + (at[9] * NC + 1) * VS, pk_h + (at[9] * NC + 2) * VS, pk_h + (at[10] * NC + 0) * VS, pk_h + (at[10] * NC + 1) * VS, pk_h + (at[10] * NC + 2) * VS, pk_h + (at[11] * NC + 0) * VS, pk_h + (at[11] * NC + 1) * VS, pk_h + (at[11] * NC + 2) * VS, pk_h + (at[12] * NC + 0) * VS, pk_h + (at[12] * NC + 1) * VS, pk_h + (at[12] * NC + 2) * VS, pk_h + (at[13] * NC + 0) * VS, pk_h + (at[13] * NC + 1) * VS, pk_h + (at[13] * NC + 2) * VS, pk_h + (at[14] * NC + 0) * VS, pk_h + (at[14] * NC + 1) * VS, pk_h + (at[14] * NC + 2) * VS, pk_h + (at[15] * NC + 0) * VS, pk_h + (at[15] * NC + 1) * VS, pk_h + (at[15] * NC + 2) * VS, pk_h + (at[16] * NC + 0) * VS, pk_h + (at[16] * NC + 1) * VS, pk_h + (at[16] * NC + 2) * VS, pk_h + (at[17] * NC + 0) * VS, pk_h + (at[17] * NC + 1) * VS, pk_h + (at[17] * NC + 2) * VS, pk_h + (at[18] * NC + 0) * VS, pk_h + (at[18] * NC + 1) * VS, pk_h + (at[18] * NC + 2) * VS, pk_h + (at[19] * NC + 0) * VS, pk_h + (at[19] * NC + 1) * VS, pk_h + (at[19] * NC + 2) * VS, pk_h + (at[20] * NC + 0) * VS, pk_h + (at[20] * NC + 1) * VS, pk_h + (at[20] * NC + 2) * VS, pk_h + (at[21] * NC + 0) * VS, pk_h + (at[21] * NC + 1) * VS, pk_h + (at[21] * NC + 2) * VS, pk_h + (at[22] * NC + 0) * VS, pk_h + (at[22] * NC + 1) * VS, pk_h + (at[22] * NC + 2) * VS, pk_h + (at[23] * NC + 0) * VS, pk_h + (at[23] * NC + 1) * VS, pk_h + (at[23] * NC + 2) * VS, pk_h + (at[24] * NC + 0) * VS, pk_h + (at[24] * NC + 1) * VS, pk_h + (at[24] * NC + 2) * VS, pk_h + (at[25] * NC + 0) * VS, pk_h + (at[25] * NC + 1) * VS, pk_h + (at[25] * NC + 2) * VS, pk_h + (at[26] * NC + 0) * VS, pk_h + (at[26] * NC + 1) * VS, pk_h + (at[26] * NC + 2) * VS, pk_h + (at[27] * NC + 0) * VS, pk_h + (at[27] * NC + 1) * VS, pk_h + (at[27] * NC + 2) * VS, pk_h + (at[28] * NC + 0) * VS, pk_h + (at[28] * NC + 1) * VS, pk_h + (at[28] * NC + 2) * VS, pk_h + (at[29] * NC + 0) * VS, pk_h + (at[29] * NC + 1) * VS, pk_h + (at[29] * NC + 2) * VS, pk_h + (at[30] * NC + 0) * VS, pk_h + (at[30] * NC + 1) * VS, pk_h + (at[30] * NC + 2) * VS, pk_h + (at[31] * NC + 0) * VS, pk_h + (at[31] * NC + 1) * VS, pk_h + (at[31] * NC + 2) * VS, pk_h + (at[32] * NC + 0) * VS, pk_h + (at[32] * NC + 1) * VS, pk_h + (at[32] * NC + 2) * VS, pk_h + (at[33] * NC + 0) * VS, pk_h + (at[33] * NC + 1) * VS, pk_h + (at[33] * NC + 2) * VS, pk_h + (at[34] * NC + 0) * VS, pk_h + (at[34] * NC + 1) * VS, pk_h + (at[34] * NC + 2) * VS, pk_h + (at[35] * NC + 0) * VS, pk_h + (at[35] * NC + 1) * VS, pk_h + (at[35] * NC + 2) * VS, pk_h + (at[36] * NC + 0) * VS, pk_h + (at[36] * NC + 1) * VS, pk_h + (at[36] * NC + 2) * VS, pk_h + (at[37] * NC + 0) * VS, pk_h + (at[37] * NC + 1) * VS, pk_h + (at[37] * NC + 2) * VS, pk_h + (at[38] * NC + 0) * VS, pk_h + (at[38] * NC + 1) * VS, pk_h + (at[38] * NC + 2) * VS, pk_h + (at[39] * NC + 0) * VS, pk_h + (at[39] * NC + 1) * VS, pk_h + (at[39] * NC + 2) * VS, pk_h + (at[40] * NC + 0) * VS, pk_h + (at[40] * NC + 1) * VS, pk_h + (at[40] * NC + 2) * VS, pk_h + (at[41] * NC + 0) * VS, pk_h + (at[41] * NC + 1) * VS, pk_h + (at[41] * NC + 2) * VS, pk_h + (at[42] * NC + 0) * VS, pk_h + (at[42] * NC + 1) * VS, pk_h + (at[42] * NC + 2) * VS, pk_h + (at[43] * NC + 0) * VS, pk_h + (at[43] * NC + 1) * VS, pk_h + (at[43] * NC + 2) * VS, pk_h + (at[44] * NC + 0) * VS, pk_h + (at[44] * NC + 1) * VS, pk_h + (at[44] * NC + 2) * VS, pk_h + (at[45] * NC + 0) * VS, pk_h + (at[45] * NC + 1) * VS, pk_h + (at[45] * NC + 2) * VS, pk_h + (at[46] * NC + 0) * VS, pk_h + (at[46] * NC + 1) * VS, pk_h + (at[46] * NC + 2) * VS, pk_h + (at[47] * NC + 0) * VS, pk_h + (at[47] * NC + 1) * VS, pk_h + (at[47] * NC + 2) * VS, pk_h + (at[48] * NC + 0) * VS, pk_h + (at[48] * NC + 1) * VS, pk_h + (at[48] * NC + 2) * VS, pk_h + (at[49] * NC + 0) * VS, pk_h + (at[49] * NC + 1) * VS, pk_h + (at[49] * NC + 2) * VS, pk_h + (at[50] * NC + 0) * VS, pk_h + (at[50] * NC + 1) * VS, pk_h + (at[50] * NC + 2) * VS, pk_h + (at[51] * NC + 0) * VS, pk_h + (at[51] * NC + 1) * VS, pk_h + (at[51] * NC + 2) * VS, pk_h + (at[52] * NC + 0) * VS, pk_h + (at[52] * NC + 1) * VS, pk_h + (at[52] * NC + 2) * VS, pk_h + (at[53] * NC + 0) * VS, pk_h + (at[53] * NC + 1) * VS, pk_h + (at[53] * NC + 2) * VS, pk_h + (at[54] * NC + 0) * VS, pk_h + (at[54] * NC + 1) * VS, pk_h + (at[54] * NC + 2) * VS, pk_h + (at[55] * NC + 0) * VS, pk_h + (at[55] * NC + 1) * VS, pk_h + (at[55] * NC + 2) * VS, pk_h + (at[56] * NC + 0) * VS, pk_h + (at[56] * NC + 1) * VS, pk_h + (at[56] * NC + 2) * VS, pk_h + (at[57] * NC + 0) * VS, pk_h + (at[57] * NC + 1) * VS, pk_h + (at[57] * NC + 2) * VS, pk_h + (at[58] * NC + 0) * VS, pk_h + (at[58] * NC + 1) * VS, pk_h + (at[58] * NC + 2) * VS, pk_h + (at[59] * NC + 0) * VS, pk_h + (at[59] * NC + 1) * VS, pk_h + (at[59] * NC + 2) * VS, pk_h + (at[60] * NC + 0) * VS, pk_h + (at[60] * NC + 1) * VS, pk_h + (at[60] * NC + 2) * VS, pk_h + (at[61] * NC + 0) * VS, pk_h + (at[61] * NC + 1) * VS, pk_h + (at[61] * NC + 2) * VS, pk_h + (at[62] * NC + 0) * VS, pk_h + (at[62] * NC + 1) * VS, pk_h + (at[62] * NC + 2) * VS, pk_h + (at[63] * NC + 0) * VS, pk_h + (at[63] * NC + 1) * VS, pk_h + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS, pk_out + (at[4] * NC + 0) * VS, pk_out + (at[4] * NC + 1) * VS, pk_out + (at[4] * NC + 2) * VS, pk_out + (at[5] * NC + 0) * VS, pk_out + (at[5] * NC + 1) * VS, pk_out + (at[5] * NC + 2) * VS, pk_out + (at[6] * NC + 0) * VS, pk_out + (at[6] * NC + 1) * VS, pk_out + (at[6] * NC + 2) * VS, pk_out + (at[7] * NC + 0) * VS, pk_out + (at[7] * NC + 1) * VS, pk_out + (at[7] * NC + 2) * VS, pk_out + (at[8] * NC + 0) * VS, pk_out + (at[8] * NC + 1) * VS, pk_out + (at[8] * NC + 2) * VS, pk_out + (at[9] * NC + 0) * VS, pk_out + (at[9] * NC + 1) * VS, pk_out + (at[9] * NC + 2) * VS, pk_out + (at[10] * NC + 0) * VS, pk_out + (at[10] * NC + 1) * VS, pk_out + (at[10] * NC + 2) * VS, pk_out + (at[11] * NC + 0) * VS, pk_out + (at[11] * NC + 1) * VS, pk_out + (at[11] * NC + 2) * VS, pk_out + (at[12] * NC + 0) * VS, pk_out + (at[12] * NC + 1) * VS, pk_out + (at[12] * NC + 2) * VS, pk_out + (at[13] * NC + 0) * VS, pk_out + (at[13] * NC + 1) * VS, pk_out + (at[13] * NC + 2) * VS, pk_out + (at[14] * NC + 0) * VS, pk_out + (at[14] * NC + 1) * VS, pk_out + (at[14] * NC + 2) * VS, pk_out + (at[15] * NC + 0) * VS, pk_out + (at[15] * NC + 1) * VS, pk_out + (at[15] * NC + 2) * VS, pk_out + (at[16] * NC + 0) * VS, pk_out + (at[16] * NC + 1) * VS, pk_out + (at[16] * NC + 2) * VS, pk_out + (at[17] * NC + 0) * VS, pk_out + (at[17] * NC + 1) * VS, pk_out + (at[17] * NC + 2) * VS, pk_out + (at[18] * NC + 0) * VS, pk_out + (at[18] * NC + 1) * VS, pk_out + (at[18] * NC + 2) * VS, pk_out + (at[19] * NC + 0) * VS, pk_out + (at[19] * NC + 1) * VS, pk_out + (at[19] * NC + 2) * VS, pk_out + (at[20] * NC + 0) * VS, pk_out + (at[20] * NC + 1) * VS, pk_out + (at[20] * NC + 2) * VS, pk_out + (at[21] * NC + 0) * VS, pk_out + (at[21] * NC + 1) * VS, pk_out + (at[21] * NC + 2) * VS, pk_out + (at[22] * NC + 0) * VS, pk_out + (at[22] * NC + 1) * VS, pk_out + (at[22] * NC + 2) * VS, pk_out + (at[23] * NC + 0) * VS, pk_out + (at[23] * NC + 1) * VS, pk_out + (at[23] * NC + 2) * VS, pk_out + (at[24] * NC + 0) * VS, pk_out + (at[24] * NC + 1) * VS, pk_out + (at[24] * NC + 2) * VS, pk_out + (at[25] * NC + 0) * VS, pk_out + (at[25] * NC + 1) * VS, pk_out + (at[25] * NC + 2) * VS, pk_out + (at[26] * NC + 0) * VS, pk_out + (at[26] * NC + 1) * VS, pk_out + (at[26] * NC + 2) * VS, pk_out + (at[27] * NC + 0) * VS, pk_out + (at[27] * NC + 1) * VS, pk_out + (at[27] * NC + 2) * VS, pk_out + (at[28] * NC + 0) * VS, pk_out + (at[28] * NC + 1) * VS, pk_out + (at[28] * NC + 2) * VS, pk_out + (at[29] * NC + 0) * VS, pk_out + (at[29] * NC + 1) * VS, pk_out + (at[29] * NC + 2) * VS, pk_out + (at[30] * NC + 0) * VS, pk_out + (at[30] * NC + 1) * VS, pk_out + (at[30] * NC + 2) * VS, pk_out + (at[31] * NC + 0) * VS, pk_out + (at[31] * NC + 1) * VS, pk_out + (at[31] * NC + 2) * VS, pk_out + (at[32] * NC + 0) * VS, pk_out + (at[32] * NC + 1) * VS, pk_out + (at[32] * NC + 2) * VS, pk_out + (at[33] * NC + 0) * VS, pk_out + (at[33] * NC + 1) * VS, pk_out + (at[33] * NC + 2) * VS, pk_out + (at[34] * NC + 0) * VS, pk_out + (at[34] * NC + 1) * VS, pk_out + (at[34] * NC + 2) * VS, pk_out + (at[35] * NC + 0) * VS, pk_out + (at[35] * NC + 1) * VS, pk_out + (at[35] * NC + 2) * VS, pk_out + (at[36] * NC + 0) * VS, pk_out + (at[36] * NC + 1) * VS, pk_out + (at[36] * NC + 2) * VS, pk_out + (at[37] * NC + 0) * VS, pk_out + (at[37] * NC + 1) * VS, pk_out + (at[37] * NC + 2) * VS, pk_out + (at[38] * NC + 0) * VS, pk_out + (at[38] * NC + 1) * VS, pk_out + (at[38] * NC + 2) * VS, pk_out + (at[39] * NC + 0) * VS, pk_out + (at[39] * NC + 1) * VS, pk_out + (at[39] * NC + 2) * VS, pk_out + (at[40] * NC + 0) * VS, pk_out + (at[40] * NC + 1) * VS, pk_out + (at[40] * NC + 2) * VS, pk_out + (at[41] * NC + 0) * VS, pk_out + (at[41] * NC + 1) * VS, pk_out + (at[41] * NC + 2) * VS, pk_out + (at[42] * NC + 0) * VS, pk_out + (at[42] * NC + 1) * VS, pk_out + (at[42] * NC + 2) * VS, pk_out + (at[43] * NC + 0) * VS, pk_out + (at[43] * NC + 1) * VS, pk_out + (at[43] * NC + 2) * VS, pk_out + (at[44] * NC + 0) * VS, pk_out + (at[44] * NC + 1) * VS, pk_out + (at[44] * NC + 2) * VS, pk_out + (at[45] * NC + 0) * VS, pk_out + (at[45] * NC + 1) * VS, pk_out + (at[45] * NC + 2) * VS, pk_out + (at[46] * NC + 0) * VS, pk_out + (at[46] * NC + 1) * VS, pk_out + (at[46] * NC + 2) * VS, pk_out + (at[47] * NC + 0) * VS, pk_out + (at[47] * NC + 1) * VS, pk_out + (at[47] * NC + 2) * VS, pk_out + (at[48] * NC + 0) * VS, pk_out + (at[48] * NC + 1) * VS, pk_out + (at[48] * NC + 2) * VS, pk_out + (at[49] * NC + 0) * VS, pk_out + (at[49] * NC + 1) * VS, pk_out + (at[49] * NC + 2) * VS, pk_out + (at[50] * NC + 0) * VS, pk_out + (at[50] * NC + 1) * VS, pk_out + (at[50] * NC + 2) * VS, pk_out + (at[51] * NC + 0) * VS, pk_out + (at[51] * NC + 1) * VS, pk_out + (at[51] * NC + 2) * VS, pk_out + (at[52] * NC + 0) * VS, pk_out + (at[52] * NC + 1) * VS, pk_out + (at[52] * NC + 2) * VS, pk_out + (at[53] * NC + 0) * VS, pk_out + (at[53] * NC + 1) * VS, pk_out + (at[53] * NC + 2) * VS, pk_out + (at[54] * NC + 0) * VS, pk_out + (at[54] * NC + 1) * VS, pk_out + (at[54] * NC + 2) * VS, pk_out + (at[55] * NC + 0) * VS, pk_out + (at[55] * NC + 1) * VS, pk_out + (at[55] * NC + 2) * VS, pk_out + (at[56] * NC + 0) * VS, pk_out + (at[56] * NC + 1) * VS, pk_out + (at[56] * NC + 2) * VS, pk_out + (at[57] * NC + 0) * VS, pk_out + (at[57] * NC + 1) * VS, pk_out + (at[57] * NC + 2) * VS, pk_out + (at[58] * NC + 0) * VS, pk_out + (at[58] * NC + 1) * VS, pk_out + (at[58] * NC + 2) * VS, pk_out + (at[59] * NC + 0) * VS, pk_out + (at[59] * NC + 1) * VS, pk_out + (at[59] * NC + 2) * VS, pk_out + (at[60] * NC + 0) * VS, pk_out + (at[60] * NC + 1) * VS, pk_out + (at[60] * NC + 2) * VS, pk_out + (at[61] * NC + 0) * VS, pk_out + (at[61] * NC + 1) * VS, pk_out + (at[61] * NC + 2) * VS, pk_out + (at[62] * NC + 0) * VS, pk_out + (at[62] * NC + 1) * VS, pk_out + (at[62] * NC + 2) * VS, pk_out + (at[63] * NC + 0) * VS, pk_out + (at[63] * NC + 1) * VS, pk_out + (at[63] * NC + 2) * VS};
          modified_mooney_rivlin_d3_tensor_product_apply_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NC * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NC; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NC; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
#pragma omp barrier
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_a_msoa_team(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_adj4,
        const geom_t *const RSTR g_adj5,
        const geom_t *const RSTR g_adj6,
        const geom_t *const RSTR g_adj7,
        const geom_t *const RSTR g_adj8,
        const geom_t *const RSTR g_det0,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_apply_macro_a_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, element_begin, element_end, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_apply_macro_a_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, element_begin, element_end, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_adj4,
        const geom_t *const RSTR g_adj5,
        const geom_t *const RSTR g_adj6,
        const geom_t *const RSTR g_adj7,
        const geom_t *const RSTR g_adj8,
        const geom_t *const RSTR g_det0,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_proteus_hex64_apply_a_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

  {
    geom_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<geom_t>(0, (size_t)ND * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_shared = n_shared_nodes[pack];
      const ptrdiff_t n_not_shared = n_contiguous - n_shared;
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const geom_t *const coordinate_components[ND] = {x, y, z};
      for (int d = 0; d < ND; ++d) {
        geom_t *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;
        const geom_t *const RSTR coordinate_component = coordinate_components[d];
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          pk_coordinate[k] = coordinate_component[owned_nodes_ptr[pack] + k];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          pk_coordinate[n_contiguous + k] = coordinate_component[ghosts[k]];
        }
      }
      const s_t *const u_components[NC] = {ux, uy, uz};
      const s_t *const h_components[NC] = {hx, hy, hz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        const s_t *const RSTR h_component = h_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
          pk_h_component[k] = h_component[node * h_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
          pk_h_component[n_contiguous + k] = h_component[node * h_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bh_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        s_t bcoordinate_data[NS * ND][VS];
        s_t badj0[NQ * VS];
        s_t badj1[NQ * VS];
        s_t badj2[NQ * VS];
        s_t badj3[NQ * VS];
        s_t badj4[NQ * VS];
        s_t badj5[NQ * VS];
        s_t badj6[NQ * VS];
        s_t badj7[NQ * VS];
        s_t badj8[NQ * VS];
        s_t bdet0[NQ * VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        const s_t *bh_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bh_streams[stream] = bh_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < ND; ++d) {
            s_t *const RSTR bcoordinate_row = bcoordinate_data[shape * ND + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bcoordinate_row[lane] = pk_coordinates[d * max_nodes_per_pack + packed_node];
            }
          }
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bh_row = bh_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bh_row[lane] = pk_h[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

    s_t coordinate_grad_ref[ND * NQ * ND * VS];
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND * VS);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
        coordinate_grad_ref + 2 * NQ * ND * VS);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
        ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

        modified_mooney_rivlin_d3_tensor_product_apply_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        for (ptrdiff_t k = 0; k < n_not_shared; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {
#pragma omp atomic update
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
#pragma omp atomic update
          global_out[ghosts[k] * out_stride] += pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa_team(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_proteus_hex64_apply_packed_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa_impl(
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    s_t *const RSTR ghost_buf,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = 16;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

  {
    geom_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<geom_t>(0, (size_t)ND * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)max_nodes_per_pack);
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)max_nodes_per_pack);

#pragma omp for schedule(static)
    for (ptrdiff_t pack = 0; pack < n_packs; ++pack) {
      const ptrdiff_t e_start = pack * n_elements_per_pack;
      const ptrdiff_t e_end = MIN(nelements, (pack + 1) * n_elements_per_pack);
      const ptrdiff_t n_contiguous = owned_nodes_ptr[pack + 1] - owned_nodes_ptr[pack];
      const ptrdiff_t n_ghost = ghost_ptr[pack + 1] - ghost_ptr[pack];
      const ptrdiff_t n_pack_nodes = n_contiguous + n_ghost;
      const idx_t *const RSTR ghosts = &ghost_idx[ghost_ptr[pack]];
      const ptrdiff_t ghost_off = ghost_ptr[pack];
      const geom_t *const coordinate_components[ND] = {x, y, z};
      for (int d = 0; d < ND; ++d) {
        geom_t *const RSTR pk_coordinate = pk_coordinates + d * max_nodes_per_pack;
        const geom_t *const RSTR coordinate_component = coordinate_components[d];
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          pk_coordinate[k] = coordinate_component[owned_nodes_ptr[pack] + k];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          pk_coordinate[n_contiguous + k] = coordinate_component[ghosts[k]];
        }
      }
      const s_t *const u_components[NC] = {ux, uy, uz};
      const s_t *const h_components[NC] = {hx, hy, hz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_u_component = pk_u + d * max_nodes_per_pack;
        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;
        const s_t *const RSTR u_component = u_components[d];
        const s_t *const RSTR h_component = h_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_u_component[k] = u_component[node * u_stride];
          pk_h_component[k] = h_component[node * h_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_u_component[n_contiguous + k] = u_component[node * u_stride];
          pk_h_component[n_contiguous + k] = h_component[node * h_stride];
        }
      }

      for (ptrdiff_t evb = e_start; evb < e_end; evb += VS) {
        const int ne = (int)MIN((ptrdiff_t)VS, e_end - evb);
        s_t bu_data[NS * NC][VS];
        s_t bh_data[NS * NC][VS];
        s_t bout_data[NS * NC][VS];
        s_t bcoordinate_data[NS * ND][VS];
        s_t badj0[NQ * VS];
        s_t badj1[NQ * VS];
        s_t badj2[NQ * VS];
        s_t badj3[NQ * VS];
        s_t badj4[NQ * VS];
        s_t badj5[NQ * VS];
        s_t badj6[NQ * VS];
        s_t badj7[NQ * VS];
        s_t badj8[NQ * VS];
        s_t bdet0[NQ * VS];
        const s_t *bu_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bu_streams[stream] = bu_data[stream];
        }
        const s_t *bh_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bh_streams[stream] = bh_data[stream];
        }
        s_t *bout_streams[NS * NC];
        for (int stream = 0; stream < NS * NC; ++stream) {
          bout_streams[stream] = bout_data[stream];
        }

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int d = 0; d < ND; ++d) {
            s_t *const RSTR bcoordinate_row = bcoordinate_data[shape * ND + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bcoordinate_row[lane] = pk_coordinates[d * max_nodes_per_pack + packed_node];
            }
          }
          for (int d = 0; d < NC; ++d) {
            s_t *const RSTR bu_row = bu_data[shape * NC + d];
            s_t *const RSTR bh_row = bh_data[shape * NC + d];
            s_t *const RSTR bout_row = bout_data[shape * NC + d];
            #pragma omp simd
            for (int lane = 0; lane < ne; ++lane) {
              const uint16_t packed_node = element_shape[evb + lane];
              bu_row[lane] = pk_u[d * max_nodes_per_pack + packed_node];
              bh_row[lane] = pk_h[d * max_nodes_per_pack + packed_node];
              bout_row[lane] = s_t(0);
            }
          }
        }

    s_t coordinate_grad_ref[ND * NQ * ND * VS];
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND * VS);
    tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
        ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
        coordinate_grad_ref + 2 * NQ * ND * VS);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
        ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

        modified_mooney_rivlin_d3_tensor_product_apply_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, bout_streams);

        for (int shape = 0; shape < NS; ++shape) {
          const uint16_t *const RSTR element_shape = elements[shape];
          for (int lane = 0; lane < ne; ++lane) {
            const ptrdiff_t packed_node = element_shape[evb + lane];
            for (int d = 0; d < NC; ++d) {
              pk_out[d * max_nodes_per_pack + packed_node] += bout_data[shape * NC + d][lane];
            }
          }
        }
      }

      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR global_out = out_components[d];
        s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          global_out[(owned_nodes_ptr[pack] + k) * out_stride] += pk_component_out[k];
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          ghost_component[ghost_off + k] = pk_component_out[n_contiguous + k];
          pk_component_out[n_contiguous + k] = s_t(0);
        }
      }
    }
  }

  s_t *const out_components[NC] = {outx, outy, outz};
#pragma omp for schedule(static)
  for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {
    const idx_t dest = ghost_reduce_dest[row];
    const ptrdiff_t begin = ghost_reduce_ptr[row];
    const ptrdiff_t end = ghost_reduce_ptr[row + 1];
    for (int d = 0; d < NC; ++d) {
      const s_t *const RSTR ghost_component = ghost_buf + d * n_ghost_entries;
      s_t sum = s_t(0);
      for (ptrdiff_t j = begin; j < end; ++j) {
        sum += ghost_component[ghost_reduce_idx[j]];
      }
      out_components[d][dest * out_stride] += sum;
    }
  }
  return SFEM_SUCCESS;
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa_team(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    void *const RSTR ghost_buf,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa(
    const int scalar_bytes,
    const ptrdiff_t n_packs,
    const ptrdiff_t n_elements_per_pack,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    const ptrdiff_t max_nodes_per_pack,
    uint16_t **const RSTR elements,
    const ptrdiff_t *const RSTR owned_nodes_ptr,
    const ptrdiff_t *const RSTR n_shared_nodes,
    const ptrdiff_t *const RSTR ghost_ptr,
    const idx_t *const RSTR ghost_idx,
    const ptrdiff_t n_ghost_entries,
    const ptrdiff_t n_ghost_reduce_rows,
    const ptrdiff_t *const RSTR ghost_reduce_ptr,
    const ptrdiff_t *const RSTR ghost_reduce_idx,
    const idx_t *const RSTR ghost_reduce_dest,
    void *const RSTR ghost_buf,
    const geom_t *const *const RSTR points,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const void *const RSTR hy,
    const void *const RSTR hz,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    void *const RSTR outy,
    void *const RSTR outz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_proteus_hex64_apply_packed_two_pass_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_apply_macro_i_msoa_impl(
    const int level,
    const ptrdiff_t,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const s_t *const RSTR hy,
    const s_t *const RSTR hz,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    s_t *const RSTR outy,
    s_t *const RSTR outz,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

  {
    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)n_macro_nodes * VS);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const h_components[NC] = {hx, hy, hz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NC] = {outx, outy, outz};

    const sfem::codegen::ElementShare share(element_begin, element_end, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int d = 0; d < ND; ++d) {
          s_t *const RSTR to = pk_coordinates + (k * ND + d) * VS;
          #pragma omp simd
          for (int lane = 0; lane < VS; ++lane) {
            to[lane] = s_t(points[d][node[lane]]);
          }
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * h_stride;
          for (int d = 0; d < NC; ++d) pk_h[(k * NC + d) * VS + lane] = h_components[d][at];
        }
        for (int i = 0; i < NC * VS; ++i) pk_out[k * NC * VS + i] = s_t(0);
      }

      Lattice::shapes(level, [&](const auto shape) {
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS, pk_h + (at[4] * NC + 0) * VS, pk_h + (at[4] * NC + 1) * VS, pk_h + (at[4] * NC + 2) * VS, pk_h + (at[5] * NC + 0) * VS, pk_h + (at[5] * NC + 1) * VS, pk_h + (at[5] * NC + 2) * VS, pk_h + (at[6] * NC + 0) * VS, pk_h + (at[6] * NC + 1) * VS, pk_h + (at[6] * NC + 2) * VS, pk_h + (at[7] * NC + 0) * VS, pk_h + (at[7] * NC + 1) * VS, pk_h + (at[7] * NC + 2) * VS, pk_h + (at[8] * NC + 0) * VS, pk_h + (at[8] * NC + 1) * VS, pk_h + (at[8] * NC + 2) * VS, pk_h + (at[9] * NC + 0) * VS, pk_h + (at[9] * NC + 1) * VS, pk_h + (at[9] * NC + 2) * VS, pk_h + (at[10] * NC + 0) * VS, pk_h + (at[10] * NC + 1) * VS, pk_h + (at[10] * NC + 2) * VS, pk_h + (at[11] * NC + 0) * VS, pk_h + (at[11] * NC + 1) * VS, pk_h + (at[11] * NC + 2) * VS, pk_h + (at[12] * NC + 0) * VS, pk_h + (at[12] * NC + 1) * VS, pk_h + (at[12] * NC + 2) * VS, pk_h + (at[13] * NC + 0) * VS, pk_h + (at[13] * NC + 1) * VS, pk_h + (at[13] * NC + 2) * VS, pk_h + (at[14] * NC + 0) * VS, pk_h + (at[14] * NC + 1) * VS, pk_h + (at[14] * NC + 2) * VS, pk_h + (at[15] * NC + 0) * VS, pk_h + (at[15] * NC + 1) * VS, pk_h + (at[15] * NC + 2) * VS, pk_h + (at[16] * NC + 0) * VS, pk_h + (at[16] * NC + 1) * VS, pk_h + (at[16] * NC + 2) * VS, pk_h + (at[17] * NC + 0) * VS, pk_h + (at[17] * NC + 1) * VS, pk_h + (at[17] * NC + 2) * VS, pk_h + (at[18] * NC + 0) * VS, pk_h + (at[18] * NC + 1) * VS, pk_h + (at[18] * NC + 2) * VS, pk_h + (at[19] * NC + 0) * VS, pk_h + (at[19] * NC + 1) * VS, pk_h + (at[19] * NC + 2) * VS, pk_h + (at[20] * NC + 0) * VS, pk_h + (at[20] * NC + 1) * VS, pk_h + (at[20] * NC + 2) * VS, pk_h + (at[21] * NC + 0) * VS, pk_h + (at[21] * NC + 1) * VS, pk_h + (at[21] * NC + 2) * VS, pk_h + (at[22] * NC + 0) * VS, pk_h + (at[22] * NC + 1) * VS, pk_h + (at[22] * NC + 2) * VS, pk_h + (at[23] * NC + 0) * VS, pk_h + (at[23] * NC + 1) * VS, pk_h + (at[23] * NC + 2) * VS, pk_h + (at[24] * NC + 0) * VS, pk_h + (at[24] * NC + 1) * VS, pk_h + (at[24] * NC + 2) * VS, pk_h + (at[25] * NC + 0) * VS, pk_h + (at[25] * NC + 1) * VS, pk_h + (at[25] * NC + 2) * VS, pk_h + (at[26] * NC + 0) * VS, pk_h + (at[26] * NC + 1) * VS, pk_h + (at[26] * NC + 2) * VS, pk_h + (at[27] * NC + 0) * VS, pk_h + (at[27] * NC + 1) * VS, pk_h + (at[27] * NC + 2) * VS, pk_h + (at[28] * NC + 0) * VS, pk_h + (at[28] * NC + 1) * VS, pk_h + (at[28] * NC + 2) * VS, pk_h + (at[29] * NC + 0) * VS, pk_h + (at[29] * NC + 1) * VS, pk_h + (at[29] * NC + 2) * VS, pk_h + (at[30] * NC + 0) * VS, pk_h + (at[30] * NC + 1) * VS, pk_h + (at[30] * NC + 2) * VS, pk_h + (at[31] * NC + 0) * VS, pk_h + (at[31] * NC + 1) * VS, pk_h + (at[31] * NC + 2) * VS, pk_h + (at[32] * NC + 0) * VS, pk_h + (at[32] * NC + 1) * VS, pk_h + (at[32] * NC + 2) * VS, pk_h + (at[33] * NC + 0) * VS, pk_h + (at[33] * NC + 1) * VS, pk_h + (at[33] * NC + 2) * VS, pk_h + (at[34] * NC + 0) * VS, pk_h + (at[34] * NC + 1) * VS, pk_h + (at[34] * NC + 2) * VS, pk_h + (at[35] * NC + 0) * VS, pk_h + (at[35] * NC + 1) * VS, pk_h + (at[35] * NC + 2) * VS, pk_h + (at[36] * NC + 0) * VS, pk_h + (at[36] * NC + 1) * VS, pk_h + (at[36] * NC + 2) * VS, pk_h + (at[37] * NC + 0) * VS, pk_h + (at[37] * NC + 1) * VS, pk_h + (at[37] * NC + 2) * VS, pk_h + (at[38] * NC + 0) * VS, pk_h + (at[38] * NC + 1) * VS, pk_h + (at[38] * NC + 2) * VS, pk_h + (at[39] * NC + 0) * VS, pk_h + (at[39] * NC + 1) * VS, pk_h + (at[39] * NC + 2) * VS, pk_h + (at[40] * NC + 0) * VS, pk_h + (at[40] * NC + 1) * VS, pk_h + (at[40] * NC + 2) * VS, pk_h + (at[41] * NC + 0) * VS, pk_h + (at[41] * NC + 1) * VS, pk_h + (at[41] * NC + 2) * VS, pk_h + (at[42] * NC + 0) * VS, pk_h + (at[42] * NC + 1) * VS, pk_h + (at[42] * NC + 2) * VS, pk_h + (at[43] * NC + 0) * VS, pk_h + (at[43] * NC + 1) * VS, pk_h + (at[43] * NC + 2) * VS, pk_h + (at[44] * NC + 0) * VS, pk_h + (at[44] * NC + 1) * VS, pk_h + (at[44] * NC + 2) * VS, pk_h + (at[45] * NC + 0) * VS, pk_h + (at[45] * NC + 1) * VS, pk_h + (at[45] * NC + 2) * VS, pk_h + (at[46] * NC + 0) * VS, pk_h + (at[46] * NC + 1) * VS, pk_h + (at[46] * NC + 2) * VS, pk_h + (at[47] * NC + 0) * VS, pk_h + (at[47] * NC + 1) * VS, pk_h + (at[47] * NC + 2) * VS, pk_h + (at[48] * NC + 0) * VS, pk_h + (at[48] * NC + 1) * VS, pk_h + (at[48] * NC + 2) * VS, pk_h + (at[49] * NC + 0) * VS, pk_h + (at[49] * NC + 1) * VS, pk_h + (at[49] * NC + 2) * VS, pk_h + (at[50] * NC + 0) * VS, pk_h + (at[50] * NC + 1) * VS, pk_h + (at[50] * NC + 2) * VS, pk_h + (at[51] * NC + 0) * VS, pk_h + (at[51] * NC + 1) * VS, pk_h + (at[51] * NC + 2) * VS, pk_h + (at[52] * NC + 0) * VS, pk_h + (at[52] * NC + 1) * VS, pk_h + (at[52] * NC + 2) * VS, pk_h + (at[53] * NC + 0) * VS, pk_h + (at[53] * NC + 1) * VS, pk_h + (at[53] * NC + 2) * VS, pk_h + (at[54] * NC + 0) * VS, pk_h + (at[54] * NC + 1) * VS, pk_h + (at[54] * NC + 2) * VS, pk_h + (at[55] * NC + 0) * VS, pk_h + (at[55] * NC + 1) * VS, pk_h + (at[55] * NC + 2) * VS, pk_h + (at[56] * NC + 0) * VS, pk_h + (at[56] * NC + 1) * VS, pk_h + (at[56] * NC + 2) * VS, pk_h + (at[57] * NC + 0) * VS, pk_h + (at[57] * NC + 1) * VS, pk_h + (at[57] * NC + 2) * VS, pk_h + (at[58] * NC + 0) * VS, pk_h + (at[58] * NC + 1) * VS, pk_h + (at[58] * NC + 2) * VS, pk_h + (at[59] * NC + 0) * VS, pk_h + (at[59] * NC + 1) * VS, pk_h + (at[59] * NC + 2) * VS, pk_h + (at[60] * NC + 0) * VS, pk_h + (at[60] * NC + 1) * VS, pk_h + (at[60] * NC + 2) * VS, pk_h + (at[61] * NC + 0) * VS, pk_h + (at[61] * NC + 1) * VS, pk_h + (at[61] * NC + 2) * VS, pk_h + (at[62] * NC + 0) * VS, pk_h + (at[62] * NC + 1) * VS, pk_h + (at[62] * NC + 2) * VS, pk_h + (at[63] * NC + 0) * VS, pk_h + (at[63] * NC + 1) * VS, pk_h + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS, pk_out + (at[4] * NC + 0) * VS, pk_out + (at[4] * NC + 1) * VS, pk_out + (at[4] * NC + 2) * VS, pk_out + (at[5] * NC + 0) * VS, pk_out + (at[5] * NC + 1) * VS, pk_out + (at[5] * NC + 2) * VS, pk_out + (at[6] * NC + 0) * VS, pk_out + (at[6] * NC + 1) * VS, pk_out + (at[6] * NC + 2) * VS, pk_out + (at[7] * NC + 0) * VS, pk_out + (at[7] * NC + 1) * VS, pk_out + (at[7] * NC + 2) * VS, pk_out + (at[8] * NC + 0) * VS, pk_out + (at[8] * NC + 1) * VS, pk_out + (at[8] * NC + 2) * VS, pk_out + (at[9] * NC + 0) * VS, pk_out + (at[9] * NC + 1) * VS, pk_out + (at[9] * NC + 2) * VS, pk_out + (at[10] * NC + 0) * VS, pk_out + (at[10] * NC + 1) * VS, pk_out + (at[10] * NC + 2) * VS, pk_out + (at[11] * NC + 0) * VS, pk_out + (at[11] * NC + 1) * VS, pk_out + (at[11] * NC + 2) * VS, pk_out + (at[12] * NC + 0) * VS, pk_out + (at[12] * NC + 1) * VS, pk_out + (at[12] * NC + 2) * VS, pk_out + (at[13] * NC + 0) * VS, pk_out + (at[13] * NC + 1) * VS, pk_out + (at[13] * NC + 2) * VS, pk_out + (at[14] * NC + 0) * VS, pk_out + (at[14] * NC + 1) * VS, pk_out + (at[14] * NC + 2) * VS, pk_out + (at[15] * NC + 0) * VS, pk_out + (at[15] * NC + 1) * VS, pk_out + (at[15] * NC + 2) * VS, pk_out + (at[16] * NC + 0) * VS, pk_out + (at[16] * NC + 1) * VS, pk_out + (at[16] * NC + 2) * VS, pk_out + (at[17] * NC + 0) * VS, pk_out + (at[17] * NC + 1) * VS, pk_out + (at[17] * NC + 2) * VS, pk_out + (at[18] * NC + 0) * VS, pk_out + (at[18] * NC + 1) * VS, pk_out + (at[18] * NC + 2) * VS, pk_out + (at[19] * NC + 0) * VS, pk_out + (at[19] * NC + 1) * VS, pk_out + (at[19] * NC + 2) * VS, pk_out + (at[20] * NC + 0) * VS, pk_out + (at[20] * NC + 1) * VS, pk_out + (at[20] * NC + 2) * VS, pk_out + (at[21] * NC + 0) * VS, pk_out + (at[21] * NC + 1) * VS, pk_out + (at[21] * NC + 2) * VS, pk_out + (at[22] * NC + 0) * VS, pk_out + (at[22] * NC + 1) * VS, pk_out + (at[22] * NC + 2) * VS, pk_out + (at[23] * NC + 0) * VS, pk_out + (at[23] * NC + 1) * VS, pk_out + (at[23] * NC + 2) * VS, pk_out + (at[24] * NC + 0) * VS, pk_out + (at[24] * NC + 1) * VS, pk_out + (at[24] * NC + 2) * VS, pk_out + (at[25] * NC + 0) * VS, pk_out + (at[25] * NC + 1) * VS, pk_out + (at[25] * NC + 2) * VS, pk_out + (at[26] * NC + 0) * VS, pk_out + (at[26] * NC + 1) * VS, pk_out + (at[26] * NC + 2) * VS, pk_out + (at[27] * NC + 0) * VS, pk_out + (at[27] * NC + 1) * VS, pk_out + (at[27] * NC + 2) * VS, pk_out + (at[28] * NC + 0) * VS, pk_out + (at[28] * NC + 1) * VS, pk_out + (at[28] * NC + 2) * VS, pk_out + (at[29] * NC + 0) * VS, pk_out + (at[29] * NC + 1) * VS, pk_out + (at[29] * NC + 2) * VS, pk_out + (at[30] * NC + 0) * VS, pk_out + (at[30] * NC + 1) * VS, pk_out + (at[30] * NC + 2) * VS, pk_out + (at[31] * NC + 0) * VS, pk_out + (at[31] * NC + 1) * VS, pk_out + (at[31] * NC + 2) * VS, pk_out + (at[32] * NC + 0) * VS, pk_out + (at[32] * NC + 1) * VS, pk_out + (at[32] * NC + 2) * VS, pk_out + (at[33] * NC + 0) * VS, pk_out + (at[33] * NC + 1) * VS, pk_out + (at[33] * NC + 2) * VS, pk_out + (at[34] * NC + 0) * VS, pk_out + (at[34] * NC + 1) * VS, pk_out + (at[34] * NC + 2) * VS, pk_out + (at[35] * NC + 0) * VS, pk_out + (at[35] * NC + 1) * VS, pk_out + (at[35] * NC + 2) * VS, pk_out + (at[36] * NC + 0) * VS, pk_out + (at[36] * NC + 1) * VS, pk_out + (at[36] * NC + 2) * VS, pk_out + (at[37] * NC + 0) * VS, pk_out + (at[37] * NC + 1) * VS, pk_out + (at[37] * NC + 2) * VS, pk_out + (at[38] * NC + 0) * VS, pk_out + (at[38] * NC + 1) * VS, pk_out + (at[38] * NC + 2) * VS, pk_out + (at[39] * NC + 0) * VS, pk_out + (at[39] * NC + 1) * VS, pk_out + (at[39] * NC + 2) * VS, pk_out + (at[40] * NC + 0) * VS, pk_out + (at[40] * NC + 1) * VS, pk_out + (at[40] * NC + 2) * VS, pk_out + (at[41] * NC + 0) * VS, pk_out + (at[41] * NC + 1) * VS, pk_out + (at[41] * NC + 2) * VS, pk_out + (at[42] * NC + 0) * VS, pk_out + (at[42] * NC + 1) * VS, pk_out + (at[42] * NC + 2) * VS, pk_out + (at[43] * NC + 0) * VS, pk_out + (at[43] * NC + 1) * VS, pk_out + (at[43] * NC + 2) * VS, pk_out + (at[44] * NC + 0) * VS, pk_out + (at[44] * NC + 1) * VS, pk_out + (at[44] * NC + 2) * VS, pk_out + (at[45] * NC + 0) * VS, pk_out + (at[45] * NC + 1) * VS, pk_out + (at[45] * NC + 2) * VS, pk_out + (at[46] * NC + 0) * VS, pk_out + (at[46] * NC + 1) * VS, pk_out + (at[46] * NC + 2) * VS, pk_out + (at[47] * NC + 0) * VS, pk_out + (at[47] * NC + 1) * VS, pk_out + (at[47] * NC + 2) * VS, pk_out + (at[48] * NC + 0) * VS, pk_out + (at[48] * NC + 1) * VS, pk_out + (at[48] * NC + 2) * VS, pk_out + (at[49] * NC + 0) * VS, pk_out + (at[49] * NC + 1) * VS, pk_out + (at[49] * NC + 2) * VS, pk_out + (at[50] * NC + 0) * VS, pk_out + (at[50] * NC + 1) * VS, pk_out + (at[50] * NC + 2) * VS, pk_out + (at[51] * NC + 0) * VS, pk_out + (at[51] * NC + 1) * VS, pk_out + (at[51] * NC + 2) * VS, pk_out + (at[52] * NC + 0) * VS, pk_out + (at[52] * NC + 1) * VS, pk_out + (at[52] * NC + 2) * VS, pk_out + (at[53] * NC + 0) * VS, pk_out + (at[53] * NC + 1) * VS, pk_out + (at[53] * NC + 2) * VS, pk_out + (at[54] * NC + 0) * VS, pk_out + (at[54] * NC + 1) * VS, pk_out + (at[54] * NC + 2) * VS, pk_out + (at[55] * NC + 0) * VS, pk_out + (at[55] * NC + 1) * VS, pk_out + (at[55] * NC + 2) * VS, pk_out + (at[56] * NC + 0) * VS, pk_out + (at[56] * NC + 1) * VS, pk_out + (at[56] * NC + 2) * VS, pk_out + (at[57] * NC + 0) * VS, pk_out + (at[57] * NC + 1) * VS, pk_out + (at[57] * NC + 2) * VS, pk_out + (at[58] * NC + 0) * VS, pk_out + (at[58] * NC + 1) * VS, pk_out + (at[58] * NC + 2) * VS, pk_out + (at[59] * NC + 0) * VS, pk_out + (at[59] * NC + 1) * VS, pk_out + (at[59] * NC + 2) * VS, pk_out + (at[60] * NC + 0) * VS, pk_out + (at[60] * NC + 1) * VS, pk_out + (at[60] * NC + 2) * VS, pk_out + (at[61] * NC + 0) * VS, pk_out + (at[61] * NC + 1) * VS, pk_out + (at[61] * NC + 2) * VS, pk_out + (at[62] * NC + 0) * VS, pk_out + (at[62] * NC + 1) * VS, pk_out + (at[62] * NC + 2) * VS, pk_out + (at[63] * NC + 0) * VS, pk_out + (at[63] * NC + 1) * VS, pk_out + (at[63] * NC + 2) * VS};
          s_t bcoordinate_data[NS * ND][VS];
          s_t badj0[NQ * VS];
          s_t badj1[NQ * VS];
          s_t badj2[NQ * VS];
          s_t badj3[NQ * VS];
          s_t badj4[NQ * VS];
          s_t badj5[NQ * VS];
          s_t badj6[NQ * VS];
          s_t badj7[NQ * VS];
          s_t badj8[NQ * VS];
          s_t bdet0[NQ * VS];
          for (int shape_node = 0; shape_node < NS; ++shape_node) {
            for (int d = 0; d < ND; ++d) {
              const s_t *const RSTR from = pk_coordinates + (at[shape_node] * ND + d) * VS;
              s_t *const RSTR to = bcoordinate_data[shape_node * ND + d];
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] = from[lane];
              }
            }
          }
      s_t coordinate_grad_ref[ND * NQ * ND * VS];
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
          coordinate_grad_ref + 0);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
          coordinate_grad_ref + NQ * ND * VS);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
          coordinate_grad_ref + 2 * NQ * ND * VS);

      s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
      geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
          ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
          modified_mooney_rivlin_d3_tensor_product_apply_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bh_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NC * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NC; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NC; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
#pragma omp barrier
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_i_msoa_team(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_apply_macro_i_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, element_begin, element_end, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_apply_macro_i_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, element_begin, element_end, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_apply_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const void *const RSTR hz,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_apply_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_proteus_hex64_apply_i_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_hessian_diag_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR out0,
    s_t *const RSTR out1,
    s_t *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int NO = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0, out1, out2};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int i = 0; i < NO * VS; ++i) pk_out[k * NO * VS + i] = s_t(0);
      }

      s_t of_macro[10][VS];
      for (int k = 0; k < 10; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_jacs[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[10][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR badj0 = of_shape[0];
        const s_t *const RSTR badj1 = of_shape[1];
        const s_t *const RSTR badj2 = of_shape[2];
        const s_t *const RSTR badj3 = of_shape[3];
        const s_t *const RSTR badj4 = of_shape[4];
        const s_t *const RSTR badj5 = of_shape[5];
        const s_t *const RSTR badj6 = of_shape[6];
        const s_t *const RSTR badj7 = of_shape[7];
        const s_t *const RSTR badj8 = of_shape[8];
        const s_t *const RSTR bdet0 = of_shape[9];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS, pk_out + (at[4] * NO + 0) * VS, pk_out + (at[4] * NO + 1) * VS, pk_out + (at[4] * NO + 2) * VS, pk_out + (at[5] * NO + 0) * VS, pk_out + (at[5] * NO + 1) * VS, pk_out + (at[5] * NO + 2) * VS, pk_out + (at[6] * NO + 0) * VS, pk_out + (at[6] * NO + 1) * VS, pk_out + (at[6] * NO + 2) * VS, pk_out + (at[7] * NO + 0) * VS, pk_out + (at[7] * NO + 1) * VS, pk_out + (at[7] * NO + 2) * VS, pk_out + (at[8] * NO + 0) * VS, pk_out + (at[8] * NO + 1) * VS, pk_out + (at[8] * NO + 2) * VS, pk_out + (at[9] * NO + 0) * VS, pk_out + (at[9] * NO + 1) * VS, pk_out + (at[9] * NO + 2) * VS, pk_out + (at[10] * NO + 0) * VS, pk_out + (at[10] * NO + 1) * VS, pk_out + (at[10] * NO + 2) * VS, pk_out + (at[11] * NO + 0) * VS, pk_out + (at[11] * NO + 1) * VS, pk_out + (at[11] * NO + 2) * VS, pk_out + (at[12] * NO + 0) * VS, pk_out + (at[12] * NO + 1) * VS, pk_out + (at[12] * NO + 2) * VS, pk_out + (at[13] * NO + 0) * VS, pk_out + (at[13] * NO + 1) * VS, pk_out + (at[13] * NO + 2) * VS, pk_out + (at[14] * NO + 0) * VS, pk_out + (at[14] * NO + 1) * VS, pk_out + (at[14] * NO + 2) * VS, pk_out + (at[15] * NO + 0) * VS, pk_out + (at[15] * NO + 1) * VS, pk_out + (at[15] * NO + 2) * VS, pk_out + (at[16] * NO + 0) * VS, pk_out + (at[16] * NO + 1) * VS, pk_out + (at[16] * NO + 2) * VS, pk_out + (at[17] * NO + 0) * VS, pk_out + (at[17] * NO + 1) * VS, pk_out + (at[17] * NO + 2) * VS, pk_out + (at[18] * NO + 0) * VS, pk_out + (at[18] * NO + 1) * VS, pk_out + (at[18] * NO + 2) * VS, pk_out + (at[19] * NO + 0) * VS, pk_out + (at[19] * NO + 1) * VS, pk_out + (at[19] * NO + 2) * VS, pk_out + (at[20] * NO + 0) * VS, pk_out + (at[20] * NO + 1) * VS, pk_out + (at[20] * NO + 2) * VS, pk_out + (at[21] * NO + 0) * VS, pk_out + (at[21] * NO + 1) * VS, pk_out + (at[21] * NO + 2) * VS, pk_out + (at[22] * NO + 0) * VS, pk_out + (at[22] * NO + 1) * VS, pk_out + (at[22] * NO + 2) * VS, pk_out + (at[23] * NO + 0) * VS, pk_out + (at[23] * NO + 1) * VS, pk_out + (at[23] * NO + 2) * VS, pk_out + (at[24] * NO + 0) * VS, pk_out + (at[24] * NO + 1) * VS, pk_out + (at[24] * NO + 2) * VS, pk_out + (at[25] * NO + 0) * VS, pk_out + (at[25] * NO + 1) * VS, pk_out + (at[25] * NO + 2) * VS, pk_out + (at[26] * NO + 0) * VS, pk_out + (at[26] * NO + 1) * VS, pk_out + (at[26] * NO + 2) * VS, pk_out + (at[27] * NO + 0) * VS, pk_out + (at[27] * NO + 1) * VS, pk_out + (at[27] * NO + 2) * VS, pk_out + (at[28] * NO + 0) * VS, pk_out + (at[28] * NO + 1) * VS, pk_out + (at[28] * NO + 2) * VS, pk_out + (at[29] * NO + 0) * VS, pk_out + (at[29] * NO + 1) * VS, pk_out + (at[29] * NO + 2) * VS, pk_out + (at[30] * NO + 0) * VS, pk_out + (at[30] * NO + 1) * VS, pk_out + (at[30] * NO + 2) * VS, pk_out + (at[31] * NO + 0) * VS, pk_out + (at[31] * NO + 1) * VS, pk_out + (at[31] * NO + 2) * VS, pk_out + (at[32] * NO + 0) * VS, pk_out + (at[32] * NO + 1) * VS, pk_out + (at[32] * NO + 2) * VS, pk_out + (at[33] * NO + 0) * VS, pk_out + (at[33] * NO + 1) * VS, pk_out + (at[33] * NO + 2) * VS, pk_out + (at[34] * NO + 0) * VS, pk_out + (at[34] * NO + 1) * VS, pk_out + (at[34] * NO + 2) * VS, pk_out + (at[35] * NO + 0) * VS, pk_out + (at[35] * NO + 1) * VS, pk_out + (at[35] * NO + 2) * VS, pk_out + (at[36] * NO + 0) * VS, pk_out + (at[36] * NO + 1) * VS, pk_out + (at[36] * NO + 2) * VS, pk_out + (at[37] * NO + 0) * VS, pk_out + (at[37] * NO + 1) * VS, pk_out + (at[37] * NO + 2) * VS, pk_out + (at[38] * NO + 0) * VS, pk_out + (at[38] * NO + 1) * VS, pk_out + (at[38] * NO + 2) * VS, pk_out + (at[39] * NO + 0) * VS, pk_out + (at[39] * NO + 1) * VS, pk_out + (at[39] * NO + 2) * VS, pk_out + (at[40] * NO + 0) * VS, pk_out + (at[40] * NO + 1) * VS, pk_out + (at[40] * NO + 2) * VS, pk_out + (at[41] * NO + 0) * VS, pk_out + (at[41] * NO + 1) * VS, pk_out + (at[41] * NO + 2) * VS, pk_out + (at[42] * NO + 0) * VS, pk_out + (at[42] * NO + 1) * VS, pk_out + (at[42] * NO + 2) * VS, pk_out + (at[43] * NO + 0) * VS, pk_out + (at[43] * NO + 1) * VS, pk_out + (at[43] * NO + 2) * VS, pk_out + (at[44] * NO + 0) * VS, pk_out + (at[44] * NO + 1) * VS, pk_out + (at[44] * NO + 2) * VS, pk_out + (at[45] * NO + 0) * VS, pk_out + (at[45] * NO + 1) * VS, pk_out + (at[45] * NO + 2) * VS, pk_out + (at[46] * NO + 0) * VS, pk_out + (at[46] * NO + 1) * VS, pk_out + (at[46] * NO + 2) * VS, pk_out + (at[47] * NO + 0) * VS, pk_out + (at[47] * NO + 1) * VS, pk_out + (at[47] * NO + 2) * VS, pk_out + (at[48] * NO + 0) * VS, pk_out + (at[48] * NO + 1) * VS, pk_out + (at[48] * NO + 2) * VS, pk_out + (at[49] * NO + 0) * VS, pk_out + (at[49] * NO + 1) * VS, pk_out + (at[49] * NO + 2) * VS, pk_out + (at[50] * NO + 0) * VS, pk_out + (at[50] * NO + 1) * VS, pk_out + (at[50] * NO + 2) * VS, pk_out + (at[51] * NO + 0) * VS, pk_out + (at[51] * NO + 1) * VS, pk_out + (at[51] * NO + 2) * VS, pk_out + (at[52] * NO + 0) * VS, pk_out + (at[52] * NO + 1) * VS, pk_out + (at[52] * NO + 2) * VS, pk_out + (at[53] * NO + 0) * VS, pk_out + (at[53] * NO + 1) * VS, pk_out + (at[53] * NO + 2) * VS, pk_out + (at[54] * NO + 0) * VS, pk_out + (at[54] * NO + 1) * VS, pk_out + (at[54] * NO + 2) * VS, pk_out + (at[55] * NO + 0) * VS, pk_out + (at[55] * NO + 1) * VS, pk_out + (at[55] * NO + 2) * VS, pk_out + (at[56] * NO + 0) * VS, pk_out + (at[56] * NO + 1) * VS, pk_out + (at[56] * NO + 2) * VS, pk_out + (at[57] * NO + 0) * VS, pk_out + (at[57] * NO + 1) * VS, pk_out + (at[57] * NO + 2) * VS, pk_out + (at[58] * NO + 0) * VS, pk_out + (at[58] * NO + 1) * VS, pk_out + (at[58] * NO + 2) * VS, pk_out + (at[59] * NO + 0) * VS, pk_out + (at[59] * NO + 1) * VS, pk_out + (at[59] * NO + 2) * VS, pk_out + (at[60] * NO + 0) * VS, pk_out + (at[60] * NO + 1) * VS, pk_out + (at[60] * NO + 2) * VS, pk_out + (at[61] * NO + 0) * VS, pk_out + (at[61] * NO + 1) * VS, pk_out + (at[61] * NO + 2) * VS, pk_out + (at[62] * NO + 0) * VS, pk_out + (at[62] * NO + 1) * VS, pk_out + (at[62] * NO + 2) * VS, pk_out + (at[63] * NO + 0) * VS, pk_out + (at[63] * NO + 1) * VS, pk_out + (at[63] * NO + 2) * VS};
          modified_mooney_rivlin_d3_tensor_product_hessian_diag_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NO * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NO; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NO; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_diag_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_adj4,
        const geom_t *const RSTR g_adj5,
        const geom_t *const RSTR g_adj6,
        const geom_t *const RSTR g_adj7,
        const geom_t *const RSTR g_adj8,
        const geom_t *const RSTR g_det0,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 3, (double *)values + 0, (double *)values + 1, (double *)values + 2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 3, (float *)values + 0, (float *)values + 1, (float *)values + 2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR out0,
    s_t *const RSTR out1,
    s_t *const RSTR out2,
    s_t *const RSTR out3,
    s_t *const RSTR out4,
    s_t *const RSTR out5,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int NO = 6;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
  const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
  const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0, out1, out2, out3, out4, out5};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int i = 0; i < NO * VS; ++i) pk_out[k * NO * VS + i] = s_t(0);
      }

      s_t of_macro[10][VS];
      for (int k = 0; k < 10; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_jacs[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[10][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR badj0 = of_shape[0];
        const s_t *const RSTR badj1 = of_shape[1];
        const s_t *const RSTR badj2 = of_shape[2];
        const s_t *const RSTR badj3 = of_shape[3];
        const s_t *const RSTR badj4 = of_shape[4];
        const s_t *const RSTR badj5 = of_shape[5];
        const s_t *const RSTR badj6 = of_shape[6];
        const s_t *const RSTR badj7 = of_shape[7];
        const s_t *const RSTR badj8 = of_shape[8];
        const s_t *const RSTR bdet0 = of_shape[9];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[0] * NO + 3) * VS, pk_out + (at[0] * NO + 4) * VS, pk_out + (at[0] * NO + 5) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[1] * NO + 3) * VS, pk_out + (at[1] * NO + 4) * VS, pk_out + (at[1] * NO + 5) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[2] * NO + 3) * VS, pk_out + (at[2] * NO + 4) * VS, pk_out + (at[2] * NO + 5) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS, pk_out + (at[3] * NO + 3) * VS, pk_out + (at[3] * NO + 4) * VS, pk_out + (at[3] * NO + 5) * VS, pk_out + (at[4] * NO + 0) * VS, pk_out + (at[4] * NO + 1) * VS, pk_out + (at[4] * NO + 2) * VS, pk_out + (at[4] * NO + 3) * VS, pk_out + (at[4] * NO + 4) * VS, pk_out + (at[4] * NO + 5) * VS, pk_out + (at[5] * NO + 0) * VS, pk_out + (at[5] * NO + 1) * VS, pk_out + (at[5] * NO + 2) * VS, pk_out + (at[5] * NO + 3) * VS, pk_out + (at[5] * NO + 4) * VS, pk_out + (at[5] * NO + 5) * VS, pk_out + (at[6] * NO + 0) * VS, pk_out + (at[6] * NO + 1) * VS, pk_out + (at[6] * NO + 2) * VS, pk_out + (at[6] * NO + 3) * VS, pk_out + (at[6] * NO + 4) * VS, pk_out + (at[6] * NO + 5) * VS, pk_out + (at[7] * NO + 0) * VS, pk_out + (at[7] * NO + 1) * VS, pk_out + (at[7] * NO + 2) * VS, pk_out + (at[7] * NO + 3) * VS, pk_out + (at[7] * NO + 4) * VS, pk_out + (at[7] * NO + 5) * VS, pk_out + (at[8] * NO + 0) * VS, pk_out + (at[8] * NO + 1) * VS, pk_out + (at[8] * NO + 2) * VS, pk_out + (at[8] * NO + 3) * VS, pk_out + (at[8] * NO + 4) * VS, pk_out + (at[8] * NO + 5) * VS, pk_out + (at[9] * NO + 0) * VS, pk_out + (at[9] * NO + 1) * VS, pk_out + (at[9] * NO + 2) * VS, pk_out + (at[9] * NO + 3) * VS, pk_out + (at[9] * NO + 4) * VS, pk_out + (at[9] * NO + 5) * VS, pk_out + (at[10] * NO + 0) * VS, pk_out + (at[10] * NO + 1) * VS, pk_out + (at[10] * NO + 2) * VS, pk_out + (at[10] * NO + 3) * VS, pk_out + (at[10] * NO + 4) * VS, pk_out + (at[10] * NO + 5) * VS, pk_out + (at[11] * NO + 0) * VS, pk_out + (at[11] * NO + 1) * VS, pk_out + (at[11] * NO + 2) * VS, pk_out + (at[11] * NO + 3) * VS, pk_out + (at[11] * NO + 4) * VS, pk_out + (at[11] * NO + 5) * VS, pk_out + (at[12] * NO + 0) * VS, pk_out + (at[12] * NO + 1) * VS, pk_out + (at[12] * NO + 2) * VS, pk_out + (at[12] * NO + 3) * VS, pk_out + (at[12] * NO + 4) * VS, pk_out + (at[12] * NO + 5) * VS, pk_out + (at[13] * NO + 0) * VS, pk_out + (at[13] * NO + 1) * VS, pk_out + (at[13] * NO + 2) * VS, pk_out + (at[13] * NO + 3) * VS, pk_out + (at[13] * NO + 4) * VS, pk_out + (at[13] * NO + 5) * VS, pk_out + (at[14] * NO + 0) * VS, pk_out + (at[14] * NO + 1) * VS, pk_out + (at[14] * NO + 2) * VS, pk_out + (at[14] * NO + 3) * VS, pk_out + (at[14] * NO + 4) * VS, pk_out + (at[14] * NO + 5) * VS, pk_out + (at[15] * NO + 0) * VS, pk_out + (at[15] * NO + 1) * VS, pk_out + (at[15] * NO + 2) * VS, pk_out + (at[15] * NO + 3) * VS, pk_out + (at[15] * NO + 4) * VS, pk_out + (at[15] * NO + 5) * VS, pk_out + (at[16] * NO + 0) * VS, pk_out + (at[16] * NO + 1) * VS, pk_out + (at[16] * NO + 2) * VS, pk_out + (at[16] * NO + 3) * VS, pk_out + (at[16] * NO + 4) * VS, pk_out + (at[16] * NO + 5) * VS, pk_out + (at[17] * NO + 0) * VS, pk_out + (at[17] * NO + 1) * VS, pk_out + (at[17] * NO + 2) * VS, pk_out + (at[17] * NO + 3) * VS, pk_out + (at[17] * NO + 4) * VS, pk_out + (at[17] * NO + 5) * VS, pk_out + (at[18] * NO + 0) * VS, pk_out + (at[18] * NO + 1) * VS, pk_out + (at[18] * NO + 2) * VS, pk_out + (at[18] * NO + 3) * VS, pk_out + (at[18] * NO + 4) * VS, pk_out + (at[18] * NO + 5) * VS, pk_out + (at[19] * NO + 0) * VS, pk_out + (at[19] * NO + 1) * VS, pk_out + (at[19] * NO + 2) * VS, pk_out + (at[19] * NO + 3) * VS, pk_out + (at[19] * NO + 4) * VS, pk_out + (at[19] * NO + 5) * VS, pk_out + (at[20] * NO + 0) * VS, pk_out + (at[20] * NO + 1) * VS, pk_out + (at[20] * NO + 2) * VS, pk_out + (at[20] * NO + 3) * VS, pk_out + (at[20] * NO + 4) * VS, pk_out + (at[20] * NO + 5) * VS, pk_out + (at[21] * NO + 0) * VS, pk_out + (at[21] * NO + 1) * VS, pk_out + (at[21] * NO + 2) * VS, pk_out + (at[21] * NO + 3) * VS, pk_out + (at[21] * NO + 4) * VS, pk_out + (at[21] * NO + 5) * VS, pk_out + (at[22] * NO + 0) * VS, pk_out + (at[22] * NO + 1) * VS, pk_out + (at[22] * NO + 2) * VS, pk_out + (at[22] * NO + 3) * VS, pk_out + (at[22] * NO + 4) * VS, pk_out + (at[22] * NO + 5) * VS, pk_out + (at[23] * NO + 0) * VS, pk_out + (at[23] * NO + 1) * VS, pk_out + (at[23] * NO + 2) * VS, pk_out + (at[23] * NO + 3) * VS, pk_out + (at[23] * NO + 4) * VS, pk_out + (at[23] * NO + 5) * VS, pk_out + (at[24] * NO + 0) * VS, pk_out + (at[24] * NO + 1) * VS, pk_out + (at[24] * NO + 2) * VS, pk_out + (at[24] * NO + 3) * VS, pk_out + (at[24] * NO + 4) * VS, pk_out + (at[24] * NO + 5) * VS, pk_out + (at[25] * NO + 0) * VS, pk_out + (at[25] * NO + 1) * VS, pk_out + (at[25] * NO + 2) * VS, pk_out + (at[25] * NO + 3) * VS, pk_out + (at[25] * NO + 4) * VS, pk_out + (at[25] * NO + 5) * VS, pk_out + (at[26] * NO + 0) * VS, pk_out + (at[26] * NO + 1) * VS, pk_out + (at[26] * NO + 2) * VS, pk_out + (at[26] * NO + 3) * VS, pk_out + (at[26] * NO + 4) * VS, pk_out + (at[26] * NO + 5) * VS, pk_out + (at[27] * NO + 0) * VS, pk_out + (at[27] * NO + 1) * VS, pk_out + (at[27] * NO + 2) * VS, pk_out + (at[27] * NO + 3) * VS, pk_out + (at[27] * NO + 4) * VS, pk_out + (at[27] * NO + 5) * VS, pk_out + (at[28] * NO + 0) * VS, pk_out + (at[28] * NO + 1) * VS, pk_out + (at[28] * NO + 2) * VS, pk_out + (at[28] * NO + 3) * VS, pk_out + (at[28] * NO + 4) * VS, pk_out + (at[28] * NO + 5) * VS, pk_out + (at[29] * NO + 0) * VS, pk_out + (at[29] * NO + 1) * VS, pk_out + (at[29] * NO + 2) * VS, pk_out + (at[29] * NO + 3) * VS, pk_out + (at[29] * NO + 4) * VS, pk_out + (at[29] * NO + 5) * VS, pk_out + (at[30] * NO + 0) * VS, pk_out + (at[30] * NO + 1) * VS, pk_out + (at[30] * NO + 2) * VS, pk_out + (at[30] * NO + 3) * VS, pk_out + (at[30] * NO + 4) * VS, pk_out + (at[30] * NO + 5) * VS, pk_out + (at[31] * NO + 0) * VS, pk_out + (at[31] * NO + 1) * VS, pk_out + (at[31] * NO + 2) * VS, pk_out + (at[31] * NO + 3) * VS, pk_out + (at[31] * NO + 4) * VS, pk_out + (at[31] * NO + 5) * VS, pk_out + (at[32] * NO + 0) * VS, pk_out + (at[32] * NO + 1) * VS, pk_out + (at[32] * NO + 2) * VS, pk_out + (at[32] * NO + 3) * VS, pk_out + (at[32] * NO + 4) * VS, pk_out + (at[32] * NO + 5) * VS, pk_out + (at[33] * NO + 0) * VS, pk_out + (at[33] * NO + 1) * VS, pk_out + (at[33] * NO + 2) * VS, pk_out + (at[33] * NO + 3) * VS, pk_out + (at[33] * NO + 4) * VS, pk_out + (at[33] * NO + 5) * VS, pk_out + (at[34] * NO + 0) * VS, pk_out + (at[34] * NO + 1) * VS, pk_out + (at[34] * NO + 2) * VS, pk_out + (at[34] * NO + 3) * VS, pk_out + (at[34] * NO + 4) * VS, pk_out + (at[34] * NO + 5) * VS, pk_out + (at[35] * NO + 0) * VS, pk_out + (at[35] * NO + 1) * VS, pk_out + (at[35] * NO + 2) * VS, pk_out + (at[35] * NO + 3) * VS, pk_out + (at[35] * NO + 4) * VS, pk_out + (at[35] * NO + 5) * VS, pk_out + (at[36] * NO + 0) * VS, pk_out + (at[36] * NO + 1) * VS, pk_out + (at[36] * NO + 2) * VS, pk_out + (at[36] * NO + 3) * VS, pk_out + (at[36] * NO + 4) * VS, pk_out + (at[36] * NO + 5) * VS, pk_out + (at[37] * NO + 0) * VS, pk_out + (at[37] * NO + 1) * VS, pk_out + (at[37] * NO + 2) * VS, pk_out + (at[37] * NO + 3) * VS, pk_out + (at[37] * NO + 4) * VS, pk_out + (at[37] * NO + 5) * VS, pk_out + (at[38] * NO + 0) * VS, pk_out + (at[38] * NO + 1) * VS, pk_out + (at[38] * NO + 2) * VS, pk_out + (at[38] * NO + 3) * VS, pk_out + (at[38] * NO + 4) * VS, pk_out + (at[38] * NO + 5) * VS, pk_out + (at[39] * NO + 0) * VS, pk_out + (at[39] * NO + 1) * VS, pk_out + (at[39] * NO + 2) * VS, pk_out + (at[39] * NO + 3) * VS, pk_out + (at[39] * NO + 4) * VS, pk_out + (at[39] * NO + 5) * VS, pk_out + (at[40] * NO + 0) * VS, pk_out + (at[40] * NO + 1) * VS, pk_out + (at[40] * NO + 2) * VS, pk_out + (at[40] * NO + 3) * VS, pk_out + (at[40] * NO + 4) * VS, pk_out + (at[40] * NO + 5) * VS, pk_out + (at[41] * NO + 0) * VS, pk_out + (at[41] * NO + 1) * VS, pk_out + (at[41] * NO + 2) * VS, pk_out + (at[41] * NO + 3) * VS, pk_out + (at[41] * NO + 4) * VS, pk_out + (at[41] * NO + 5) * VS, pk_out + (at[42] * NO + 0) * VS, pk_out + (at[42] * NO + 1) * VS, pk_out + (at[42] * NO + 2) * VS, pk_out + (at[42] * NO + 3) * VS, pk_out + (at[42] * NO + 4) * VS, pk_out + (at[42] * NO + 5) * VS, pk_out + (at[43] * NO + 0) * VS, pk_out + (at[43] * NO + 1) * VS, pk_out + (at[43] * NO + 2) * VS, pk_out + (at[43] * NO + 3) * VS, pk_out + (at[43] * NO + 4) * VS, pk_out + (at[43] * NO + 5) * VS, pk_out + (at[44] * NO + 0) * VS, pk_out + (at[44] * NO + 1) * VS, pk_out + (at[44] * NO + 2) * VS, pk_out + (at[44] * NO + 3) * VS, pk_out + (at[44] * NO + 4) * VS, pk_out + (at[44] * NO + 5) * VS, pk_out + (at[45] * NO + 0) * VS, pk_out + (at[45] * NO + 1) * VS, pk_out + (at[45] * NO + 2) * VS, pk_out + (at[45] * NO + 3) * VS, pk_out + (at[45] * NO + 4) * VS, pk_out + (at[45] * NO + 5) * VS, pk_out + (at[46] * NO + 0) * VS, pk_out + (at[46] * NO + 1) * VS, pk_out + (at[46] * NO + 2) * VS, pk_out + (at[46] * NO + 3) * VS, pk_out + (at[46] * NO + 4) * VS, pk_out + (at[46] * NO + 5) * VS, pk_out + (at[47] * NO + 0) * VS, pk_out + (at[47] * NO + 1) * VS, pk_out + (at[47] * NO + 2) * VS, pk_out + (at[47] * NO + 3) * VS, pk_out + (at[47] * NO + 4) * VS, pk_out + (at[47] * NO + 5) * VS, pk_out + (at[48] * NO + 0) * VS, pk_out + (at[48] * NO + 1) * VS, pk_out + (at[48] * NO + 2) * VS, pk_out + (at[48] * NO + 3) * VS, pk_out + (at[48] * NO + 4) * VS, pk_out + (at[48] * NO + 5) * VS, pk_out + (at[49] * NO + 0) * VS, pk_out + (at[49] * NO + 1) * VS, pk_out + (at[49] * NO + 2) * VS, pk_out + (at[49] * NO + 3) * VS, pk_out + (at[49] * NO + 4) * VS, pk_out + (at[49] * NO + 5) * VS, pk_out + (at[50] * NO + 0) * VS, pk_out + (at[50] * NO + 1) * VS, pk_out + (at[50] * NO + 2) * VS, pk_out + (at[50] * NO + 3) * VS, pk_out + (at[50] * NO + 4) * VS, pk_out + (at[50] * NO + 5) * VS, pk_out + (at[51] * NO + 0) * VS, pk_out + (at[51] * NO + 1) * VS, pk_out + (at[51] * NO + 2) * VS, pk_out + (at[51] * NO + 3) * VS, pk_out + (at[51] * NO + 4) * VS, pk_out + (at[51] * NO + 5) * VS, pk_out + (at[52] * NO + 0) * VS, pk_out + (at[52] * NO + 1) * VS, pk_out + (at[52] * NO + 2) * VS, pk_out + (at[52] * NO + 3) * VS, pk_out + (at[52] * NO + 4) * VS, pk_out + (at[52] * NO + 5) * VS, pk_out + (at[53] * NO + 0) * VS, pk_out + (at[53] * NO + 1) * VS, pk_out + (at[53] * NO + 2) * VS, pk_out + (at[53] * NO + 3) * VS, pk_out + (at[53] * NO + 4) * VS, pk_out + (at[53] * NO + 5) * VS, pk_out + (at[54] * NO + 0) * VS, pk_out + (at[54] * NO + 1) * VS, pk_out + (at[54] * NO + 2) * VS, pk_out + (at[54] * NO + 3) * VS, pk_out + (at[54] * NO + 4) * VS, pk_out + (at[54] * NO + 5) * VS, pk_out + (at[55] * NO + 0) * VS, pk_out + (at[55] * NO + 1) * VS, pk_out + (at[55] * NO + 2) * VS, pk_out + (at[55] * NO + 3) * VS, pk_out + (at[55] * NO + 4) * VS, pk_out + (at[55] * NO + 5) * VS, pk_out + (at[56] * NO + 0) * VS, pk_out + (at[56] * NO + 1) * VS, pk_out + (at[56] * NO + 2) * VS, pk_out + (at[56] * NO + 3) * VS, pk_out + (at[56] * NO + 4) * VS, pk_out + (at[56] * NO + 5) * VS, pk_out + (at[57] * NO + 0) * VS, pk_out + (at[57] * NO + 1) * VS, pk_out + (at[57] * NO + 2) * VS, pk_out + (at[57] * NO + 3) * VS, pk_out + (at[57] * NO + 4) * VS, pk_out + (at[57] * NO + 5) * VS, pk_out + (at[58] * NO + 0) * VS, pk_out + (at[58] * NO + 1) * VS, pk_out + (at[58] * NO + 2) * VS, pk_out + (at[58] * NO + 3) * VS, pk_out + (at[58] * NO + 4) * VS, pk_out + (at[58] * NO + 5) * VS, pk_out + (at[59] * NO + 0) * VS, pk_out + (at[59] * NO + 1) * VS, pk_out + (at[59] * NO + 2) * VS, pk_out + (at[59] * NO + 3) * VS, pk_out + (at[59] * NO + 4) * VS, pk_out + (at[59] * NO + 5) * VS, pk_out + (at[60] * NO + 0) * VS, pk_out + (at[60] * NO + 1) * VS, pk_out + (at[60] * NO + 2) * VS, pk_out + (at[60] * NO + 3) * VS, pk_out + (at[60] * NO + 4) * VS, pk_out + (at[60] * NO + 5) * VS, pk_out + (at[61] * NO + 0) * VS, pk_out + (at[61] * NO + 1) * VS, pk_out + (at[61] * NO + 2) * VS, pk_out + (at[61] * NO + 3) * VS, pk_out + (at[61] * NO + 4) * VS, pk_out + (at[61] * NO + 5) * VS, pk_out + (at[62] * NO + 0) * VS, pk_out + (at[62] * NO + 1) * VS, pk_out + (at[62] * NO + 2) * VS, pk_out + (at[62] * NO + 3) * VS, pk_out + (at[62] * NO + 4) * VS, pk_out + (at[62] * NO + 5) * VS, pk_out + (at[63] * NO + 0) * VS, pk_out + (at[63] * NO + 1) * VS, pk_out + (at[63] * NO + 2) * VS, pk_out + (at[63] * NO + 3) * VS, pk_out + (at[63] * NO + 4) * VS, pk_out + (at[63] * NO + 5) * VS};
          modified_mooney_rivlin_d3_tensor_product_hessian_block_diag_sym_block<s_t, NQ, NS, VS>(ne, 0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NO * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NO; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NO; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_adj4,
        const geom_t *const RSTR g_adj5,
        const geom_t *const RSTR g_adj6,
        const geom_t *const RSTR g_adj7,
        const geom_t *const RSTR g_adj8,
        const geom_t *const RSTR g_det0,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 6, (double *)values + 0, (double *)values + 1, (double *)values + 2, (double *)values + 3, (double *)values + 4, (double *)values + 5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 6, (float *)values + 0, (float *)values + 1, (float *)values + 2, (float *)values + 3, (float *)values + 4, (float *)values + 5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_hessian_diag_macro_i_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR out0,
    s_t *const RSTR out1,
    s_t *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int NO = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)n_macro_nodes * VS);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0, out1, out2};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int d = 0; d < ND; ++d) {
          s_t *const RSTR to = pk_coordinates + (k * ND + d) * VS;
          #pragma omp simd
          for (int lane = 0; lane < VS; ++lane) {
            to[lane] = s_t(points[d][node[lane]]);
          }
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int i = 0; i < NO * VS; ++i) pk_out[k * NO * VS + i] = s_t(0);
      }

      Lattice::shapes(level, [&](const auto shape) {
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS, pk_out + (at[4] * NO + 0) * VS, pk_out + (at[4] * NO + 1) * VS, pk_out + (at[4] * NO + 2) * VS, pk_out + (at[5] * NO + 0) * VS, pk_out + (at[5] * NO + 1) * VS, pk_out + (at[5] * NO + 2) * VS, pk_out + (at[6] * NO + 0) * VS, pk_out + (at[6] * NO + 1) * VS, pk_out + (at[6] * NO + 2) * VS, pk_out + (at[7] * NO + 0) * VS, pk_out + (at[7] * NO + 1) * VS, pk_out + (at[7] * NO + 2) * VS, pk_out + (at[8] * NO + 0) * VS, pk_out + (at[8] * NO + 1) * VS, pk_out + (at[8] * NO + 2) * VS, pk_out + (at[9] * NO + 0) * VS, pk_out + (at[9] * NO + 1) * VS, pk_out + (at[9] * NO + 2) * VS, pk_out + (at[10] * NO + 0) * VS, pk_out + (at[10] * NO + 1) * VS, pk_out + (at[10] * NO + 2) * VS, pk_out + (at[11] * NO + 0) * VS, pk_out + (at[11] * NO + 1) * VS, pk_out + (at[11] * NO + 2) * VS, pk_out + (at[12] * NO + 0) * VS, pk_out + (at[12] * NO + 1) * VS, pk_out + (at[12] * NO + 2) * VS, pk_out + (at[13] * NO + 0) * VS, pk_out + (at[13] * NO + 1) * VS, pk_out + (at[13] * NO + 2) * VS, pk_out + (at[14] * NO + 0) * VS, pk_out + (at[14] * NO + 1) * VS, pk_out + (at[14] * NO + 2) * VS, pk_out + (at[15] * NO + 0) * VS, pk_out + (at[15] * NO + 1) * VS, pk_out + (at[15] * NO + 2) * VS, pk_out + (at[16] * NO + 0) * VS, pk_out + (at[16] * NO + 1) * VS, pk_out + (at[16] * NO + 2) * VS, pk_out + (at[17] * NO + 0) * VS, pk_out + (at[17] * NO + 1) * VS, pk_out + (at[17] * NO + 2) * VS, pk_out + (at[18] * NO + 0) * VS, pk_out + (at[18] * NO + 1) * VS, pk_out + (at[18] * NO + 2) * VS, pk_out + (at[19] * NO + 0) * VS, pk_out + (at[19] * NO + 1) * VS, pk_out + (at[19] * NO + 2) * VS, pk_out + (at[20] * NO + 0) * VS, pk_out + (at[20] * NO + 1) * VS, pk_out + (at[20] * NO + 2) * VS, pk_out + (at[21] * NO + 0) * VS, pk_out + (at[21] * NO + 1) * VS, pk_out + (at[21] * NO + 2) * VS, pk_out + (at[22] * NO + 0) * VS, pk_out + (at[22] * NO + 1) * VS, pk_out + (at[22] * NO + 2) * VS, pk_out + (at[23] * NO + 0) * VS, pk_out + (at[23] * NO + 1) * VS, pk_out + (at[23] * NO + 2) * VS, pk_out + (at[24] * NO + 0) * VS, pk_out + (at[24] * NO + 1) * VS, pk_out + (at[24] * NO + 2) * VS, pk_out + (at[25] * NO + 0) * VS, pk_out + (at[25] * NO + 1) * VS, pk_out + (at[25] * NO + 2) * VS, pk_out + (at[26] * NO + 0) * VS, pk_out + (at[26] * NO + 1) * VS, pk_out + (at[26] * NO + 2) * VS, pk_out + (at[27] * NO + 0) * VS, pk_out + (at[27] * NO + 1) * VS, pk_out + (at[27] * NO + 2) * VS, pk_out + (at[28] * NO + 0) * VS, pk_out + (at[28] * NO + 1) * VS, pk_out + (at[28] * NO + 2) * VS, pk_out + (at[29] * NO + 0) * VS, pk_out + (at[29] * NO + 1) * VS, pk_out + (at[29] * NO + 2) * VS, pk_out + (at[30] * NO + 0) * VS, pk_out + (at[30] * NO + 1) * VS, pk_out + (at[30] * NO + 2) * VS, pk_out + (at[31] * NO + 0) * VS, pk_out + (at[31] * NO + 1) * VS, pk_out + (at[31] * NO + 2) * VS, pk_out + (at[32] * NO + 0) * VS, pk_out + (at[32] * NO + 1) * VS, pk_out + (at[32] * NO + 2) * VS, pk_out + (at[33] * NO + 0) * VS, pk_out + (at[33] * NO + 1) * VS, pk_out + (at[33] * NO + 2) * VS, pk_out + (at[34] * NO + 0) * VS, pk_out + (at[34] * NO + 1) * VS, pk_out + (at[34] * NO + 2) * VS, pk_out + (at[35] * NO + 0) * VS, pk_out + (at[35] * NO + 1) * VS, pk_out + (at[35] * NO + 2) * VS, pk_out + (at[36] * NO + 0) * VS, pk_out + (at[36] * NO + 1) * VS, pk_out + (at[36] * NO + 2) * VS, pk_out + (at[37] * NO + 0) * VS, pk_out + (at[37] * NO + 1) * VS, pk_out + (at[37] * NO + 2) * VS, pk_out + (at[38] * NO + 0) * VS, pk_out + (at[38] * NO + 1) * VS, pk_out + (at[38] * NO + 2) * VS, pk_out + (at[39] * NO + 0) * VS, pk_out + (at[39] * NO + 1) * VS, pk_out + (at[39] * NO + 2) * VS, pk_out + (at[40] * NO + 0) * VS, pk_out + (at[40] * NO + 1) * VS, pk_out + (at[40] * NO + 2) * VS, pk_out + (at[41] * NO + 0) * VS, pk_out + (at[41] * NO + 1) * VS, pk_out + (at[41] * NO + 2) * VS, pk_out + (at[42] * NO + 0) * VS, pk_out + (at[42] * NO + 1) * VS, pk_out + (at[42] * NO + 2) * VS, pk_out + (at[43] * NO + 0) * VS, pk_out + (at[43] * NO + 1) * VS, pk_out + (at[43] * NO + 2) * VS, pk_out + (at[44] * NO + 0) * VS, pk_out + (at[44] * NO + 1) * VS, pk_out + (at[44] * NO + 2) * VS, pk_out + (at[45] * NO + 0) * VS, pk_out + (at[45] * NO + 1) * VS, pk_out + (at[45] * NO + 2) * VS, pk_out + (at[46] * NO + 0) * VS, pk_out + (at[46] * NO + 1) * VS, pk_out + (at[46] * NO + 2) * VS, pk_out + (at[47] * NO + 0) * VS, pk_out + (at[47] * NO + 1) * VS, pk_out + (at[47] * NO + 2) * VS, pk_out + (at[48] * NO + 0) * VS, pk_out + (at[48] * NO + 1) * VS, pk_out + (at[48] * NO + 2) * VS, pk_out + (at[49] * NO + 0) * VS, pk_out + (at[49] * NO + 1) * VS, pk_out + (at[49] * NO + 2) * VS, pk_out + (at[50] * NO + 0) * VS, pk_out + (at[50] * NO + 1) * VS, pk_out + (at[50] * NO + 2) * VS, pk_out + (at[51] * NO + 0) * VS, pk_out + (at[51] * NO + 1) * VS, pk_out + (at[51] * NO + 2) * VS, pk_out + (at[52] * NO + 0) * VS, pk_out + (at[52] * NO + 1) * VS, pk_out + (at[52] * NO + 2) * VS, pk_out + (at[53] * NO + 0) * VS, pk_out + (at[53] * NO + 1) * VS, pk_out + (at[53] * NO + 2) * VS, pk_out + (at[54] * NO + 0) * VS, pk_out + (at[54] * NO + 1) * VS, pk_out + (at[54] * NO + 2) * VS, pk_out + (at[55] * NO + 0) * VS, pk_out + (at[55] * NO + 1) * VS, pk_out + (at[55] * NO + 2) * VS, pk_out + (at[56] * NO + 0) * VS, pk_out + (at[56] * NO + 1) * VS, pk_out + (at[56] * NO + 2) * VS, pk_out + (at[57] * NO + 0) * VS, pk_out + (at[57] * NO + 1) * VS, pk_out + (at[57] * NO + 2) * VS, pk_out + (at[58] * NO + 0) * VS, pk_out + (at[58] * NO + 1) * VS, pk_out + (at[58] * NO + 2) * VS, pk_out + (at[59] * NO + 0) * VS, pk_out + (at[59] * NO + 1) * VS, pk_out + (at[59] * NO + 2) * VS, pk_out + (at[60] * NO + 0) * VS, pk_out + (at[60] * NO + 1) * VS, pk_out + (at[60] * NO + 2) * VS, pk_out + (at[61] * NO + 0) * VS, pk_out + (at[61] * NO + 1) * VS, pk_out + (at[61] * NO + 2) * VS, pk_out + (at[62] * NO + 0) * VS, pk_out + (at[62] * NO + 1) * VS, pk_out + (at[62] * NO + 2) * VS, pk_out + (at[63] * NO + 0) * VS, pk_out + (at[63] * NO + 1) * VS, pk_out + (at[63] * NO + 2) * VS};
          s_t bcoordinate_data[NS * ND][VS];
          s_t badj0[NQ * VS];
          s_t badj1[NQ * VS];
          s_t badj2[NQ * VS];
          s_t badj3[NQ * VS];
          s_t badj4[NQ * VS];
          s_t badj5[NQ * VS];
          s_t badj6[NQ * VS];
          s_t badj7[NQ * VS];
          s_t badj8[NQ * VS];
          s_t bdet0[NQ * VS];
          for (int shape_node = 0; shape_node < NS; ++shape_node) {
            for (int d = 0; d < ND; ++d) {
              const s_t *const RSTR from = pk_coordinates + (at[shape_node] * ND + d) * VS;
              s_t *const RSTR to = bcoordinate_data[shape_node * ND + d];
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] = from[lane];
              }
            }
          }
      s_t coordinate_grad_ref[ND * NQ * ND * VS];
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
          coordinate_grad_ref + 0);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
          coordinate_grad_ref + NQ * ND * VS);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
          coordinate_grad_ref + 2 * NQ * ND * VS);

      s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
      geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
          ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
          modified_mooney_rivlin_d3_tensor_product_hessian_diag_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NO * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NO; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NO; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_diag_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_diag_macro_i_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 3, (double *)values + 0, (double *)values + 1, (double *)values + 2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_diag_macro_i_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 3, (float *)values + 0, (float *)values + 1, (float *)values + 2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_diag_i_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_macro_i_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const ptrdiff_t out_stride,
    s_t *const RSTR out0,
    s_t *const RSTR out1,
    s_t *const RSTR out2,
    s_t *const RSTR out3,
    s_t *const RSTR out4,
    s_t *const RSTR out5,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 3;
  static constexpr int NO = 6;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

#pragma omp parallel
  {
    s_t *const RSTR pk_coordinates = sfem::codegen::thread_scratch<s_t>(0, (size_t)ND * (size_t)n_macro_nodes * VS);
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux, uy, uz};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0, out1, out2, out3, out4, out5};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        idx_t repeated[VS];
        const idx_t *const RSTR node = sfem::codegen::whole_block<VS>(macro_elements[k] + evb, n_filled, repeated);
        for (int d = 0; d < ND; ++d) {
          s_t *const RSTR to = pk_coordinates + (k * ND + d) * VS;
          #pragma omp simd
          for (int lane = 0; lane < VS; ++lane) {
            to[lane] = s_t(points[d][node[lane]]);
          }
        }
        for (int lane = 0; lane < VS; ++lane) {
          const ptrdiff_t at = ptrdiff_t(node[lane]) * u_stride;
          for (int d = 0; d < NC; ++d) pk_u[(k * NC + d) * VS + lane] = u_components[d][at];
        }
        for (int i = 0; i < NO * VS; ++i) pk_out[k * NO * VS + i] = s_t(0);
      }

      Lattice::shapes(level, [&](const auto shape) {
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS, pk_u + (at[4] * NC + 0) * VS, pk_u + (at[4] * NC + 1) * VS, pk_u + (at[4] * NC + 2) * VS, pk_u + (at[5] * NC + 0) * VS, pk_u + (at[5] * NC + 1) * VS, pk_u + (at[5] * NC + 2) * VS, pk_u + (at[6] * NC + 0) * VS, pk_u + (at[6] * NC + 1) * VS, pk_u + (at[6] * NC + 2) * VS, pk_u + (at[7] * NC + 0) * VS, pk_u + (at[7] * NC + 1) * VS, pk_u + (at[7] * NC + 2) * VS, pk_u + (at[8] * NC + 0) * VS, pk_u + (at[8] * NC + 1) * VS, pk_u + (at[8] * NC + 2) * VS, pk_u + (at[9] * NC + 0) * VS, pk_u + (at[9] * NC + 1) * VS, pk_u + (at[9] * NC + 2) * VS, pk_u + (at[10] * NC + 0) * VS, pk_u + (at[10] * NC + 1) * VS, pk_u + (at[10] * NC + 2) * VS, pk_u + (at[11] * NC + 0) * VS, pk_u + (at[11] * NC + 1) * VS, pk_u + (at[11] * NC + 2) * VS, pk_u + (at[12] * NC + 0) * VS, pk_u + (at[12] * NC + 1) * VS, pk_u + (at[12] * NC + 2) * VS, pk_u + (at[13] * NC + 0) * VS, pk_u + (at[13] * NC + 1) * VS, pk_u + (at[13] * NC + 2) * VS, pk_u + (at[14] * NC + 0) * VS, pk_u + (at[14] * NC + 1) * VS, pk_u + (at[14] * NC + 2) * VS, pk_u + (at[15] * NC + 0) * VS, pk_u + (at[15] * NC + 1) * VS, pk_u + (at[15] * NC + 2) * VS, pk_u + (at[16] * NC + 0) * VS, pk_u + (at[16] * NC + 1) * VS, pk_u + (at[16] * NC + 2) * VS, pk_u + (at[17] * NC + 0) * VS, pk_u + (at[17] * NC + 1) * VS, pk_u + (at[17] * NC + 2) * VS, pk_u + (at[18] * NC + 0) * VS, pk_u + (at[18] * NC + 1) * VS, pk_u + (at[18] * NC + 2) * VS, pk_u + (at[19] * NC + 0) * VS, pk_u + (at[19] * NC + 1) * VS, pk_u + (at[19] * NC + 2) * VS, pk_u + (at[20] * NC + 0) * VS, pk_u + (at[20] * NC + 1) * VS, pk_u + (at[20] * NC + 2) * VS, pk_u + (at[21] * NC + 0) * VS, pk_u + (at[21] * NC + 1) * VS, pk_u + (at[21] * NC + 2) * VS, pk_u + (at[22] * NC + 0) * VS, pk_u + (at[22] * NC + 1) * VS, pk_u + (at[22] * NC + 2) * VS, pk_u + (at[23] * NC + 0) * VS, pk_u + (at[23] * NC + 1) * VS, pk_u + (at[23] * NC + 2) * VS, pk_u + (at[24] * NC + 0) * VS, pk_u + (at[24] * NC + 1) * VS, pk_u + (at[24] * NC + 2) * VS, pk_u + (at[25] * NC + 0) * VS, pk_u + (at[25] * NC + 1) * VS, pk_u + (at[25] * NC + 2) * VS, pk_u + (at[26] * NC + 0) * VS, pk_u + (at[26] * NC + 1) * VS, pk_u + (at[26] * NC + 2) * VS, pk_u + (at[27] * NC + 0) * VS, pk_u + (at[27] * NC + 1) * VS, pk_u + (at[27] * NC + 2) * VS, pk_u + (at[28] * NC + 0) * VS, pk_u + (at[28] * NC + 1) * VS, pk_u + (at[28] * NC + 2) * VS, pk_u + (at[29] * NC + 0) * VS, pk_u + (at[29] * NC + 1) * VS, pk_u + (at[29] * NC + 2) * VS, pk_u + (at[30] * NC + 0) * VS, pk_u + (at[30] * NC + 1) * VS, pk_u + (at[30] * NC + 2) * VS, pk_u + (at[31] * NC + 0) * VS, pk_u + (at[31] * NC + 1) * VS, pk_u + (at[31] * NC + 2) * VS, pk_u + (at[32] * NC + 0) * VS, pk_u + (at[32] * NC + 1) * VS, pk_u + (at[32] * NC + 2) * VS, pk_u + (at[33] * NC + 0) * VS, pk_u + (at[33] * NC + 1) * VS, pk_u + (at[33] * NC + 2) * VS, pk_u + (at[34] * NC + 0) * VS, pk_u + (at[34] * NC + 1) * VS, pk_u + (at[34] * NC + 2) * VS, pk_u + (at[35] * NC + 0) * VS, pk_u + (at[35] * NC + 1) * VS, pk_u + (at[35] * NC + 2) * VS, pk_u + (at[36] * NC + 0) * VS, pk_u + (at[36] * NC + 1) * VS, pk_u + (at[36] * NC + 2) * VS, pk_u + (at[37] * NC + 0) * VS, pk_u + (at[37] * NC + 1) * VS, pk_u + (at[37] * NC + 2) * VS, pk_u + (at[38] * NC + 0) * VS, pk_u + (at[38] * NC + 1) * VS, pk_u + (at[38] * NC + 2) * VS, pk_u + (at[39] * NC + 0) * VS, pk_u + (at[39] * NC + 1) * VS, pk_u + (at[39] * NC + 2) * VS, pk_u + (at[40] * NC + 0) * VS, pk_u + (at[40] * NC + 1) * VS, pk_u + (at[40] * NC + 2) * VS, pk_u + (at[41] * NC + 0) * VS, pk_u + (at[41] * NC + 1) * VS, pk_u + (at[41] * NC + 2) * VS, pk_u + (at[42] * NC + 0) * VS, pk_u + (at[42] * NC + 1) * VS, pk_u + (at[42] * NC + 2) * VS, pk_u + (at[43] * NC + 0) * VS, pk_u + (at[43] * NC + 1) * VS, pk_u + (at[43] * NC + 2) * VS, pk_u + (at[44] * NC + 0) * VS, pk_u + (at[44] * NC + 1) * VS, pk_u + (at[44] * NC + 2) * VS, pk_u + (at[45] * NC + 0) * VS, pk_u + (at[45] * NC + 1) * VS, pk_u + (at[45] * NC + 2) * VS, pk_u + (at[46] * NC + 0) * VS, pk_u + (at[46] * NC + 1) * VS, pk_u + (at[46] * NC + 2) * VS, pk_u + (at[47] * NC + 0) * VS, pk_u + (at[47] * NC + 1) * VS, pk_u + (at[47] * NC + 2) * VS, pk_u + (at[48] * NC + 0) * VS, pk_u + (at[48] * NC + 1) * VS, pk_u + (at[48] * NC + 2) * VS, pk_u + (at[49] * NC + 0) * VS, pk_u + (at[49] * NC + 1) * VS, pk_u + (at[49] * NC + 2) * VS, pk_u + (at[50] * NC + 0) * VS, pk_u + (at[50] * NC + 1) * VS, pk_u + (at[50] * NC + 2) * VS, pk_u + (at[51] * NC + 0) * VS, pk_u + (at[51] * NC + 1) * VS, pk_u + (at[51] * NC + 2) * VS, pk_u + (at[52] * NC + 0) * VS, pk_u + (at[52] * NC + 1) * VS, pk_u + (at[52] * NC + 2) * VS, pk_u + (at[53] * NC + 0) * VS, pk_u + (at[53] * NC + 1) * VS, pk_u + (at[53] * NC + 2) * VS, pk_u + (at[54] * NC + 0) * VS, pk_u + (at[54] * NC + 1) * VS, pk_u + (at[54] * NC + 2) * VS, pk_u + (at[55] * NC + 0) * VS, pk_u + (at[55] * NC + 1) * VS, pk_u + (at[55] * NC + 2) * VS, pk_u + (at[56] * NC + 0) * VS, pk_u + (at[56] * NC + 1) * VS, pk_u + (at[56] * NC + 2) * VS, pk_u + (at[57] * NC + 0) * VS, pk_u + (at[57] * NC + 1) * VS, pk_u + (at[57] * NC + 2) * VS, pk_u + (at[58] * NC + 0) * VS, pk_u + (at[58] * NC + 1) * VS, pk_u + (at[58] * NC + 2) * VS, pk_u + (at[59] * NC + 0) * VS, pk_u + (at[59] * NC + 1) * VS, pk_u + (at[59] * NC + 2) * VS, pk_u + (at[60] * NC + 0) * VS, pk_u + (at[60] * NC + 1) * VS, pk_u + (at[60] * NC + 2) * VS, pk_u + (at[61] * NC + 0) * VS, pk_u + (at[61] * NC + 1) * VS, pk_u + (at[61] * NC + 2) * VS, pk_u + (at[62] * NC + 0) * VS, pk_u + (at[62] * NC + 1) * VS, pk_u + (at[62] * NC + 2) * VS, pk_u + (at[63] * NC + 0) * VS, pk_u + (at[63] * NC + 1) * VS, pk_u + (at[63] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[0] * NO + 3) * VS, pk_out + (at[0] * NO + 4) * VS, pk_out + (at[0] * NO + 5) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[1] * NO + 3) * VS, pk_out + (at[1] * NO + 4) * VS, pk_out + (at[1] * NO + 5) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[2] * NO + 3) * VS, pk_out + (at[2] * NO + 4) * VS, pk_out + (at[2] * NO + 5) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS, pk_out + (at[3] * NO + 3) * VS, pk_out + (at[3] * NO + 4) * VS, pk_out + (at[3] * NO + 5) * VS, pk_out + (at[4] * NO + 0) * VS, pk_out + (at[4] * NO + 1) * VS, pk_out + (at[4] * NO + 2) * VS, pk_out + (at[4] * NO + 3) * VS, pk_out + (at[4] * NO + 4) * VS, pk_out + (at[4] * NO + 5) * VS, pk_out + (at[5] * NO + 0) * VS, pk_out + (at[5] * NO + 1) * VS, pk_out + (at[5] * NO + 2) * VS, pk_out + (at[5] * NO + 3) * VS, pk_out + (at[5] * NO + 4) * VS, pk_out + (at[5] * NO + 5) * VS, pk_out + (at[6] * NO + 0) * VS, pk_out + (at[6] * NO + 1) * VS, pk_out + (at[6] * NO + 2) * VS, pk_out + (at[6] * NO + 3) * VS, pk_out + (at[6] * NO + 4) * VS, pk_out + (at[6] * NO + 5) * VS, pk_out + (at[7] * NO + 0) * VS, pk_out + (at[7] * NO + 1) * VS, pk_out + (at[7] * NO + 2) * VS, pk_out + (at[7] * NO + 3) * VS, pk_out + (at[7] * NO + 4) * VS, pk_out + (at[7] * NO + 5) * VS, pk_out + (at[8] * NO + 0) * VS, pk_out + (at[8] * NO + 1) * VS, pk_out + (at[8] * NO + 2) * VS, pk_out + (at[8] * NO + 3) * VS, pk_out + (at[8] * NO + 4) * VS, pk_out + (at[8] * NO + 5) * VS, pk_out + (at[9] * NO + 0) * VS, pk_out + (at[9] * NO + 1) * VS, pk_out + (at[9] * NO + 2) * VS, pk_out + (at[9] * NO + 3) * VS, pk_out + (at[9] * NO + 4) * VS, pk_out + (at[9] * NO + 5) * VS, pk_out + (at[10] * NO + 0) * VS, pk_out + (at[10] * NO + 1) * VS, pk_out + (at[10] * NO + 2) * VS, pk_out + (at[10] * NO + 3) * VS, pk_out + (at[10] * NO + 4) * VS, pk_out + (at[10] * NO + 5) * VS, pk_out + (at[11] * NO + 0) * VS, pk_out + (at[11] * NO + 1) * VS, pk_out + (at[11] * NO + 2) * VS, pk_out + (at[11] * NO + 3) * VS, pk_out + (at[11] * NO + 4) * VS, pk_out + (at[11] * NO + 5) * VS, pk_out + (at[12] * NO + 0) * VS, pk_out + (at[12] * NO + 1) * VS, pk_out + (at[12] * NO + 2) * VS, pk_out + (at[12] * NO + 3) * VS, pk_out + (at[12] * NO + 4) * VS, pk_out + (at[12] * NO + 5) * VS, pk_out + (at[13] * NO + 0) * VS, pk_out + (at[13] * NO + 1) * VS, pk_out + (at[13] * NO + 2) * VS, pk_out + (at[13] * NO + 3) * VS, pk_out + (at[13] * NO + 4) * VS, pk_out + (at[13] * NO + 5) * VS, pk_out + (at[14] * NO + 0) * VS, pk_out + (at[14] * NO + 1) * VS, pk_out + (at[14] * NO + 2) * VS, pk_out + (at[14] * NO + 3) * VS, pk_out + (at[14] * NO + 4) * VS, pk_out + (at[14] * NO + 5) * VS, pk_out + (at[15] * NO + 0) * VS, pk_out + (at[15] * NO + 1) * VS, pk_out + (at[15] * NO + 2) * VS, pk_out + (at[15] * NO + 3) * VS, pk_out + (at[15] * NO + 4) * VS, pk_out + (at[15] * NO + 5) * VS, pk_out + (at[16] * NO + 0) * VS, pk_out + (at[16] * NO + 1) * VS, pk_out + (at[16] * NO + 2) * VS, pk_out + (at[16] * NO + 3) * VS, pk_out + (at[16] * NO + 4) * VS, pk_out + (at[16] * NO + 5) * VS, pk_out + (at[17] * NO + 0) * VS, pk_out + (at[17] * NO + 1) * VS, pk_out + (at[17] * NO + 2) * VS, pk_out + (at[17] * NO + 3) * VS, pk_out + (at[17] * NO + 4) * VS, pk_out + (at[17] * NO + 5) * VS, pk_out + (at[18] * NO + 0) * VS, pk_out + (at[18] * NO + 1) * VS, pk_out + (at[18] * NO + 2) * VS, pk_out + (at[18] * NO + 3) * VS, pk_out + (at[18] * NO + 4) * VS, pk_out + (at[18] * NO + 5) * VS, pk_out + (at[19] * NO + 0) * VS, pk_out + (at[19] * NO + 1) * VS, pk_out + (at[19] * NO + 2) * VS, pk_out + (at[19] * NO + 3) * VS, pk_out + (at[19] * NO + 4) * VS, pk_out + (at[19] * NO + 5) * VS, pk_out + (at[20] * NO + 0) * VS, pk_out + (at[20] * NO + 1) * VS, pk_out + (at[20] * NO + 2) * VS, pk_out + (at[20] * NO + 3) * VS, pk_out + (at[20] * NO + 4) * VS, pk_out + (at[20] * NO + 5) * VS, pk_out + (at[21] * NO + 0) * VS, pk_out + (at[21] * NO + 1) * VS, pk_out + (at[21] * NO + 2) * VS, pk_out + (at[21] * NO + 3) * VS, pk_out + (at[21] * NO + 4) * VS, pk_out + (at[21] * NO + 5) * VS, pk_out + (at[22] * NO + 0) * VS, pk_out + (at[22] * NO + 1) * VS, pk_out + (at[22] * NO + 2) * VS, pk_out + (at[22] * NO + 3) * VS, pk_out + (at[22] * NO + 4) * VS, pk_out + (at[22] * NO + 5) * VS, pk_out + (at[23] * NO + 0) * VS, pk_out + (at[23] * NO + 1) * VS, pk_out + (at[23] * NO + 2) * VS, pk_out + (at[23] * NO + 3) * VS, pk_out + (at[23] * NO + 4) * VS, pk_out + (at[23] * NO + 5) * VS, pk_out + (at[24] * NO + 0) * VS, pk_out + (at[24] * NO + 1) * VS, pk_out + (at[24] * NO + 2) * VS, pk_out + (at[24] * NO + 3) * VS, pk_out + (at[24] * NO + 4) * VS, pk_out + (at[24] * NO + 5) * VS, pk_out + (at[25] * NO + 0) * VS, pk_out + (at[25] * NO + 1) * VS, pk_out + (at[25] * NO + 2) * VS, pk_out + (at[25] * NO + 3) * VS, pk_out + (at[25] * NO + 4) * VS, pk_out + (at[25] * NO + 5) * VS, pk_out + (at[26] * NO + 0) * VS, pk_out + (at[26] * NO + 1) * VS, pk_out + (at[26] * NO + 2) * VS, pk_out + (at[26] * NO + 3) * VS, pk_out + (at[26] * NO + 4) * VS, pk_out + (at[26] * NO + 5) * VS, pk_out + (at[27] * NO + 0) * VS, pk_out + (at[27] * NO + 1) * VS, pk_out + (at[27] * NO + 2) * VS, pk_out + (at[27] * NO + 3) * VS, pk_out + (at[27] * NO + 4) * VS, pk_out + (at[27] * NO + 5) * VS, pk_out + (at[28] * NO + 0) * VS, pk_out + (at[28] * NO + 1) * VS, pk_out + (at[28] * NO + 2) * VS, pk_out + (at[28] * NO + 3) * VS, pk_out + (at[28] * NO + 4) * VS, pk_out + (at[28] * NO + 5) * VS, pk_out + (at[29] * NO + 0) * VS, pk_out + (at[29] * NO + 1) * VS, pk_out + (at[29] * NO + 2) * VS, pk_out + (at[29] * NO + 3) * VS, pk_out + (at[29] * NO + 4) * VS, pk_out + (at[29] * NO + 5) * VS, pk_out + (at[30] * NO + 0) * VS, pk_out + (at[30] * NO + 1) * VS, pk_out + (at[30] * NO + 2) * VS, pk_out + (at[30] * NO + 3) * VS, pk_out + (at[30] * NO + 4) * VS, pk_out + (at[30] * NO + 5) * VS, pk_out + (at[31] * NO + 0) * VS, pk_out + (at[31] * NO + 1) * VS, pk_out + (at[31] * NO + 2) * VS, pk_out + (at[31] * NO + 3) * VS, pk_out + (at[31] * NO + 4) * VS, pk_out + (at[31] * NO + 5) * VS, pk_out + (at[32] * NO + 0) * VS, pk_out + (at[32] * NO + 1) * VS, pk_out + (at[32] * NO + 2) * VS, pk_out + (at[32] * NO + 3) * VS, pk_out + (at[32] * NO + 4) * VS, pk_out + (at[32] * NO + 5) * VS, pk_out + (at[33] * NO + 0) * VS, pk_out + (at[33] * NO + 1) * VS, pk_out + (at[33] * NO + 2) * VS, pk_out + (at[33] * NO + 3) * VS, pk_out + (at[33] * NO + 4) * VS, pk_out + (at[33] * NO + 5) * VS, pk_out + (at[34] * NO + 0) * VS, pk_out + (at[34] * NO + 1) * VS, pk_out + (at[34] * NO + 2) * VS, pk_out + (at[34] * NO + 3) * VS, pk_out + (at[34] * NO + 4) * VS, pk_out + (at[34] * NO + 5) * VS, pk_out + (at[35] * NO + 0) * VS, pk_out + (at[35] * NO + 1) * VS, pk_out + (at[35] * NO + 2) * VS, pk_out + (at[35] * NO + 3) * VS, pk_out + (at[35] * NO + 4) * VS, pk_out + (at[35] * NO + 5) * VS, pk_out + (at[36] * NO + 0) * VS, pk_out + (at[36] * NO + 1) * VS, pk_out + (at[36] * NO + 2) * VS, pk_out + (at[36] * NO + 3) * VS, pk_out + (at[36] * NO + 4) * VS, pk_out + (at[36] * NO + 5) * VS, pk_out + (at[37] * NO + 0) * VS, pk_out + (at[37] * NO + 1) * VS, pk_out + (at[37] * NO + 2) * VS, pk_out + (at[37] * NO + 3) * VS, pk_out + (at[37] * NO + 4) * VS, pk_out + (at[37] * NO + 5) * VS, pk_out + (at[38] * NO + 0) * VS, pk_out + (at[38] * NO + 1) * VS, pk_out + (at[38] * NO + 2) * VS, pk_out + (at[38] * NO + 3) * VS, pk_out + (at[38] * NO + 4) * VS, pk_out + (at[38] * NO + 5) * VS, pk_out + (at[39] * NO + 0) * VS, pk_out + (at[39] * NO + 1) * VS, pk_out + (at[39] * NO + 2) * VS, pk_out + (at[39] * NO + 3) * VS, pk_out + (at[39] * NO + 4) * VS, pk_out + (at[39] * NO + 5) * VS, pk_out + (at[40] * NO + 0) * VS, pk_out + (at[40] * NO + 1) * VS, pk_out + (at[40] * NO + 2) * VS, pk_out + (at[40] * NO + 3) * VS, pk_out + (at[40] * NO + 4) * VS, pk_out + (at[40] * NO + 5) * VS, pk_out + (at[41] * NO + 0) * VS, pk_out + (at[41] * NO + 1) * VS, pk_out + (at[41] * NO + 2) * VS, pk_out + (at[41] * NO + 3) * VS, pk_out + (at[41] * NO + 4) * VS, pk_out + (at[41] * NO + 5) * VS, pk_out + (at[42] * NO + 0) * VS, pk_out + (at[42] * NO + 1) * VS, pk_out + (at[42] * NO + 2) * VS, pk_out + (at[42] * NO + 3) * VS, pk_out + (at[42] * NO + 4) * VS, pk_out + (at[42] * NO + 5) * VS, pk_out + (at[43] * NO + 0) * VS, pk_out + (at[43] * NO + 1) * VS, pk_out + (at[43] * NO + 2) * VS, pk_out + (at[43] * NO + 3) * VS, pk_out + (at[43] * NO + 4) * VS, pk_out + (at[43] * NO + 5) * VS, pk_out + (at[44] * NO + 0) * VS, pk_out + (at[44] * NO + 1) * VS, pk_out + (at[44] * NO + 2) * VS, pk_out + (at[44] * NO + 3) * VS, pk_out + (at[44] * NO + 4) * VS, pk_out + (at[44] * NO + 5) * VS, pk_out + (at[45] * NO + 0) * VS, pk_out + (at[45] * NO + 1) * VS, pk_out + (at[45] * NO + 2) * VS, pk_out + (at[45] * NO + 3) * VS, pk_out + (at[45] * NO + 4) * VS, pk_out + (at[45] * NO + 5) * VS, pk_out + (at[46] * NO + 0) * VS, pk_out + (at[46] * NO + 1) * VS, pk_out + (at[46] * NO + 2) * VS, pk_out + (at[46] * NO + 3) * VS, pk_out + (at[46] * NO + 4) * VS, pk_out + (at[46] * NO + 5) * VS, pk_out + (at[47] * NO + 0) * VS, pk_out + (at[47] * NO + 1) * VS, pk_out + (at[47] * NO + 2) * VS, pk_out + (at[47] * NO + 3) * VS, pk_out + (at[47] * NO + 4) * VS, pk_out + (at[47] * NO + 5) * VS, pk_out + (at[48] * NO + 0) * VS, pk_out + (at[48] * NO + 1) * VS, pk_out + (at[48] * NO + 2) * VS, pk_out + (at[48] * NO + 3) * VS, pk_out + (at[48] * NO + 4) * VS, pk_out + (at[48] * NO + 5) * VS, pk_out + (at[49] * NO + 0) * VS, pk_out + (at[49] * NO + 1) * VS, pk_out + (at[49] * NO + 2) * VS, pk_out + (at[49] * NO + 3) * VS, pk_out + (at[49] * NO + 4) * VS, pk_out + (at[49] * NO + 5) * VS, pk_out + (at[50] * NO + 0) * VS, pk_out + (at[50] * NO + 1) * VS, pk_out + (at[50] * NO + 2) * VS, pk_out + (at[50] * NO + 3) * VS, pk_out + (at[50] * NO + 4) * VS, pk_out + (at[50] * NO + 5) * VS, pk_out + (at[51] * NO + 0) * VS, pk_out + (at[51] * NO + 1) * VS, pk_out + (at[51] * NO + 2) * VS, pk_out + (at[51] * NO + 3) * VS, pk_out + (at[51] * NO + 4) * VS, pk_out + (at[51] * NO + 5) * VS, pk_out + (at[52] * NO + 0) * VS, pk_out + (at[52] * NO + 1) * VS, pk_out + (at[52] * NO + 2) * VS, pk_out + (at[52] * NO + 3) * VS, pk_out + (at[52] * NO + 4) * VS, pk_out + (at[52] * NO + 5) * VS, pk_out + (at[53] * NO + 0) * VS, pk_out + (at[53] * NO + 1) * VS, pk_out + (at[53] * NO + 2) * VS, pk_out + (at[53] * NO + 3) * VS, pk_out + (at[53] * NO + 4) * VS, pk_out + (at[53] * NO + 5) * VS, pk_out + (at[54] * NO + 0) * VS, pk_out + (at[54] * NO + 1) * VS, pk_out + (at[54] * NO + 2) * VS, pk_out + (at[54] * NO + 3) * VS, pk_out + (at[54] * NO + 4) * VS, pk_out + (at[54] * NO + 5) * VS, pk_out + (at[55] * NO + 0) * VS, pk_out + (at[55] * NO + 1) * VS, pk_out + (at[55] * NO + 2) * VS, pk_out + (at[55] * NO + 3) * VS, pk_out + (at[55] * NO + 4) * VS, pk_out + (at[55] * NO + 5) * VS, pk_out + (at[56] * NO + 0) * VS, pk_out + (at[56] * NO + 1) * VS, pk_out + (at[56] * NO + 2) * VS, pk_out + (at[56] * NO + 3) * VS, pk_out + (at[56] * NO + 4) * VS, pk_out + (at[56] * NO + 5) * VS, pk_out + (at[57] * NO + 0) * VS, pk_out + (at[57] * NO + 1) * VS, pk_out + (at[57] * NO + 2) * VS, pk_out + (at[57] * NO + 3) * VS, pk_out + (at[57] * NO + 4) * VS, pk_out + (at[57] * NO + 5) * VS, pk_out + (at[58] * NO + 0) * VS, pk_out + (at[58] * NO + 1) * VS, pk_out + (at[58] * NO + 2) * VS, pk_out + (at[58] * NO + 3) * VS, pk_out + (at[58] * NO + 4) * VS, pk_out + (at[58] * NO + 5) * VS, pk_out + (at[59] * NO + 0) * VS, pk_out + (at[59] * NO + 1) * VS, pk_out + (at[59] * NO + 2) * VS, pk_out + (at[59] * NO + 3) * VS, pk_out + (at[59] * NO + 4) * VS, pk_out + (at[59] * NO + 5) * VS, pk_out + (at[60] * NO + 0) * VS, pk_out + (at[60] * NO + 1) * VS, pk_out + (at[60] * NO + 2) * VS, pk_out + (at[60] * NO + 3) * VS, pk_out + (at[60] * NO + 4) * VS, pk_out + (at[60] * NO + 5) * VS, pk_out + (at[61] * NO + 0) * VS, pk_out + (at[61] * NO + 1) * VS, pk_out + (at[61] * NO + 2) * VS, pk_out + (at[61] * NO + 3) * VS, pk_out + (at[61] * NO + 4) * VS, pk_out + (at[61] * NO + 5) * VS, pk_out + (at[62] * NO + 0) * VS, pk_out + (at[62] * NO + 1) * VS, pk_out + (at[62] * NO + 2) * VS, pk_out + (at[62] * NO + 3) * VS, pk_out + (at[62] * NO + 4) * VS, pk_out + (at[62] * NO + 5) * VS, pk_out + (at[63] * NO + 0) * VS, pk_out + (at[63] * NO + 1) * VS, pk_out + (at[63] * NO + 2) * VS, pk_out + (at[63] * NO + 3) * VS, pk_out + (at[63] * NO + 4) * VS, pk_out + (at[63] * NO + 5) * VS};
          s_t bcoordinate_data[NS * ND][VS];
          s_t badj0[NQ * VS];
          s_t badj1[NQ * VS];
          s_t badj2[NQ * VS];
          s_t badj3[NQ * VS];
          s_t badj4[NQ * VS];
          s_t badj5[NQ * VS];
          s_t badj6[NQ * VS];
          s_t badj7[NQ * VS];
          s_t badj8[NQ * VS];
          s_t bdet0[NQ * VS];
          for (int shape_node = 0; shape_node < NS; ++shape_node) {
            for (int d = 0; d < ND; ++d) {
              const s_t *const RSTR from = pk_coordinates + (at[shape_node] * ND + d) * VS;
              s_t *const RSTR to = bcoordinate_data[shape_node * ND + d];
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] = from[lane];
              }
            }
          }
      s_t coordinate_grad_ref[ND * NQ * ND * VS];
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
          coordinate_grad_ref + 0);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
          coordinate_grad_ref + NQ * ND * VS);
      tensor_gradient_contiguous<s_t, NQ, NS, VS, 3>(
          ne, isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
          coordinate_grad_ref + 2 * NQ * ND * VS);

      s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
      geometry_jacobian_adjugate_and_determinant<s_t, ND, NQ, VS>(
          ne, coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
          modified_mooney_rivlin_d3_tensor_product_hessian_block_diag_sym_block<s_t, NQ, NS, VS>(ne, VS, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_streams, bout_streams);
        });
      });

      Lattice::nodes(level, [&](const int k, const bool inside) {
        const idx_t *const RSTR node = macro_elements[k] + evb;
        const s_t *const RSTR from = pk_out + k * NO * VS;
        for (int lane = 0; lane < n_filled; ++lane) {
          const ptrdiff_t to = ptrdiff_t(node[lane]) * out_stride;
          if (inside || !share.shares(node[lane])) {
            for (int d = 0; d < NO; ++d) out_components[d][to] += from[d * VS + lane];
          } else {
            for (int d = 0; d < NO; ++d) {
#pragma omp atomic update
              out_components[d][to] += from[d * VS + lane];
            }
          }
        }
      });
    }
  }
  return SFEM_SUCCESS;
}

}  // namespace codegen
}  // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_macro_i_msoa_impl<sfem::codegen::OneElement<64>, double>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 6, (double *)values + 0, (double *)values + 1, (double *)values + 2, (double *)values + 3, (double *)values + 4, (double *)values + 5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_macro_i_msoa_impl<sfem::codegen::OneElement<64>, float>(1, nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 6, (float *)values + 0, (float *)values + 1, (float *)values + 2, (float *)values + 3, (float *)values + 4, (float *)values + 5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static SFEM_INLINE void modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_find_cols(
    const idx_t *const RSTR targets,
    const idx_t *const RSTR row,
    const int lenrow,
    idx_t *const RSTR ks) {
  for (int d = 0; d < 64; ++d) {
    ks[d] = 0;
  }
  for (int k = 0; k < lenrow; ++k) {
    for (int d = 0; d < 64; ++d) {
      ks[d] += row[k] < targets[d];
    }
  }
}

template <typename s_t, typename v_t, typename Owned>
static SFEM_INLINE void modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    const Owned &owned,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  static constexpr int NC = 3;
  static constexpr int NS = 64;
  count_t entries[NS * NS];
  idx_t ks[NS];
  bool has_row[NS];
  for (int i = 0; i < NS; ++i) {
    const idx_t dof_i = ev[i];
    const count_t row_begin = rowptr[dof_i];
    const int lenrow = (int)(rowptr[dof_i + 1] - row_begin);
    const idx_t *const RSTR cols = &colidx[row_begin];
    has_row[i] = lenrow > 0 && owned(dof_i);
    modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_find_cols(ev, cols, lenrow, ks);
    for (int j = 0; j < NS; ++j) {
      entries[i * NS + j] = row_begin + ks[j];
    }
  }
  for (int i = 0; i < NS; ++i) {
    if (has_row[i]) {
      for (int j = 0; j < NS; ++j) {
        v_t *const block = &values[(ptrdiff_t)entries[i * NS + j] * NC * NC];
        for (int bi = 0; bi < NC; ++bi) {
          const int row = bi * NS + i;
          for (int bj = 0; bj < NC; ++bj) {
            const int col = bj * NS + j;
            block[bi * NC + bj] += v_t(element_matrix[row * (NC * NS) + col]);
          }
        }
      }
    }
  }
}

template <typename s_t>
static SFEM_INLINE void modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_scatter_block_diag_sym(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    s_t *const RSTR values) {
  static constexpr int NC = 3;
  static constexpr int NS = 64;
  static constexpr int NDOFS = NC * NS;
  static constexpr int SYM_DIM = (NC * (NC + 1)) / 2;
  for (int i = 0; i < NS; ++i) {
    s_t *const block = &values[(ptrdiff_t)ev[i] * SYM_DIM];
    int sym = 0;
    for (int bi = 0; bi < NC; ++bi) {
      const int row = bi * NS + i;
      for (int bj = bi; bj < NC; ++bj) {
        const int col = bj * NS + i;
#pragma omp atomic update
        block[sym++] += element_matrix[row * NDOFS + col];
      }
    }
  }
}

template <typename s_t, typename v_t, typename g_t, int FORMAT, bool PROJECT = false>
static int modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl(
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    const s_t *const RSTR uz,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values,
    const count_t *const RSTR n2e_ptr,
    const element_idx_t *const RSTR n2e_idx,
    const int *const RSTR,
    const ptrdiff_t,
    const ptrdiff_t,
    const idx_t *const RSTR,
    const idx_t *const RSTR,
    idx_t *const RSTR,
    idx_t *const RSTR) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int NDOFS = NC * NS;
  const s_t *const u_components[NC] = {ux, uy, uz};
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();

  static_assert(FORMAT == 1 || FORMAT == 6,
                "this kernel has no scatter for the requested matrix format");
  auto assemble_element = [&](const ptrdiff_t element, [[maybe_unused]] const auto &owned) {
    idx_t ev[NS];
    s_t element_matrix[NDOFS * NDOFS];
    s_t bcoordinate_data[NS * ND];
    s_t bu_data[NS * NC];
    s_t badj0[NQ];
    s_t badj1[NQ];
    s_t badj2[NQ];
    s_t badj3[NQ];
    s_t badj4[NQ];
    s_t badj5[NQ];
    s_t badj6[NQ];
    s_t badj7[NQ];
    s_t badj8[NQ];
    s_t bdet0[NQ];

    for (int shape = 0; shape < NS; ++shape) {
      const idx_t node = elements[shape][element];
      ev[shape] = node;
      for (int d = 0; d < ND; ++d) {
        bcoordinate_data[shape * ND + d] = s_t(points[d][node]);
        bu_data[shape * NC + d] = u_components[d][node * u_stride];
      }
    }

    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
        coordinate_grad_ref + 2 * NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
        coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

    modified_mooney_rivlin_d3_tensor_product_direct_hessian_tensor_product_element_matrix<s_t, NQ, NS, PROJECT>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, c1, c2, kappa, bu_data, element_matrix);

    if constexpr (FORMAT == 1) {
      modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_scatter_bsr(ev, element_matrix, owned, rowptr, colidx, values);
    } else if constexpr (FORMAT == 6) {
      modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_scatter_block_diag_sym(ev, element_matrix, values);
    }
  };
  if constexpr (FORMAT == 1) {
    sfem::codegen::owner_computes(NS, nnodes, elements, rowptr, n2e_ptr, n2e_idx, assemble_element);
  } else {
#pragma omp parallel for schedule(static)
  for (ptrdiff_t element = 0; element < nelements; ++element) {
    assemble_element(element, [](const ptrdiff_t) { return true; });
  }
  }

  return SFEM_SUCCESS;
}

} // namespace codegen
} // namespace sfem

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_bsr_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const count_t *const RSTR rowptr,
        const idx_t *const RSTR colidx,
        void *const RSTR values,
        const count_t *const RSTR n2e_ptr,
        const element_idx_t *const RSTR n2e_idx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<double, double, geom_t, 1>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<double, float, geom_t, 1>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<float, float, geom_t, 1>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_bsr_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_bsr_psd_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        const count_t *const RSTR rowptr,
        const idx_t *const RSTR colidx,
        void *const RSTR values,
        const count_t *const RSTR n2e_ptr,
        const element_idx_t *const RSTR n2e_idx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<double, double, geom_t, 1, true>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<double, float, geom_t, 1, true>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<float, float, geom_t, 1, true>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_bsr_psd_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_psd_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        void *const RSTR values
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<double, double, geom_t, 6, true>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, nullptr, nullptr, (double *)values, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_proteus_hex64_hessian_i_msoa_assemble_impl<float, float, geom_t, 6, true>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, nullptr, nullptr, (float *)values, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_proteus_hex64_hessian_block_diag_sym_psd_i_msoa", -1, (int)scalar_bytes);
}
