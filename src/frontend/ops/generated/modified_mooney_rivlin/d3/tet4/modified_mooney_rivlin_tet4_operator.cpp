#include <cstdio>
#include <type_traits>
#include "modified_mooney_rivlin_d3_simplex_local.hpp"
#include "modified_mooney_rivlin_d3_simplex_hessian.hpp"
#include "quad_tet_q1.hpp"
#include "tet4_q1.hpp"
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
#include "smesh_tet4_inline.hpp"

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

static const KernelDiagnostics modified_mooney_rivlin_tet4_objective_soa_diagnostics_data = {
  "modified_mooney_rivlin_tet4_objective_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  3,
  12,
  0,
  0,
  0,
  1,
  1,
  {111, 143, 2, 0, 1, 0, 1, 0},
  {111, 143, 2, 0, 1, 0, 1, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *modified_mooney_rivlin_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_impl(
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
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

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
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS};
          modified_mooney_rivlin_d3_simplex_tet4_objective_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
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

extern "C" int modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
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
        return sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_objective_steps_a_msoa(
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
        return sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_objective_steps_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_tet4_gradient_soa_diagnostics_data = {
  "modified_mooney_rivlin_tet4_gradient_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  3,
  12,
  0,
  0,
  0,
  12,
  12,
  {169, 195, 2, 0, 1, 0, 1, 0},
  {169, 195, 2, 0, 1, 0, 1, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *modified_mooney_rivlin_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tet4_gradient_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_gradient_packed_i_msoa_impl(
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
  static constexpr int NS = 4;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];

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

      const geom_t *const RSTR pack_x = pk_coordinates + 0 * max_nodes_per_pack;
      const geom_t *const RSTR pack_y = pk_coordinates + 1 * max_nodes_per_pack;
      const geom_t *const RSTR pack_z = pk_coordinates + 2 * max_nodes_per_pack;
      const s_t *const RSTR pack_u0 = pk_u + 0 * max_nodes_per_pack;
      const s_t *const RSTR pack_u1 = pk_u + 1 * max_nodes_per_pack;
      const s_t *const RSTR pack_u2 = pk_u + 2 * max_nodes_per_pack;
      static constexpr int LANES = 64;
      for (ptrdiff_t evb = e_start; evb < e_end; evb += LANES) {
        const int ne = (int)MIN((ptrdiff_t)LANES, e_end - evb);
        const uint16_t *const RSTR nodes0 = elements[0] + evb;
        const uint16_t *const RSTR nodes1 = elements[1] + evb;
        const uint16_t *const RSTR nodes2 = elements[2] + evb;
        const uint16_t *const RSTR nodes3 = elements[3] + evb;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          #pragma omp simd
          for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t node0 = nodes0[lane];
          const ptrdiff_t node1 = nodes1[lane];
          const ptrdiff_t node2 = nodes2[lane];
          const ptrdiff_t node3 = nodes3[lane];
          geom_t jacobian_adj0;
          geom_t jacobian_adj1;
          geom_t jacobian_adj2;
          geom_t jacobian_adj3;
          geom_t jacobian_adj4;
          geom_t jacobian_adj5;
          geom_t jacobian_adj6;
          geom_t jacobian_adj7;
          geom_t jacobian_adj8;
          geom_t jacobian_det0;
          smesh::tet4_adjugate_and_det(pack_x[node0], pack_x[node1], pack_x[node2], pack_x[node3], pack_y[node0], pack_y[node1], pack_y[node2], pack_y[node3], pack_z[node0], pack_z[node1], pack_z[node2], pack_z[node3], &jacobian_adj0, &jacobian_adj1, &jacobian_adj2, &jacobian_adj3, &jacobian_adj4, &jacobian_adj5, &jacobian_adj6, &jacobian_adj7, &jacobian_adj8, &jacobian_det0);
          const s_t adj_lane0 = jacobian_adj0;
          const s_t adj_lane1 = jacobian_adj1;
          const s_t adj_lane2 = jacobian_adj2;
          const s_t adj_lane3 = jacobian_adj3;
          const s_t adj_lane4 = jacobian_adj4;
          const s_t adj_lane5 = jacobian_adj5;
          const s_t adj_lane6 = jacobian_adj6;
          const s_t adj_lane7 = jacobian_adj7;
          const s_t adj_lane8 = jacobian_adj8;
          const s_t det_lane0 = jacobian_det0;
          const s_t gu_ref0 = -(pack_u0[node0]) + pack_u0[node1];
          const s_t gu_ref1 = -(pack_u0[node0]) + pack_u0[node2];
          const s_t gu_ref2 = -(pack_u0[node0]) + pack_u0[node3];
          const s_t gu_ref3 = -(pack_u1[node0]) + pack_u1[node1];
          const s_t gu_ref4 = -(pack_u1[node0]) + pack_u1[node2];
          const s_t gu_ref5 = -(pack_u1[node0]) + pack_u1[node3];
          const s_t gu_ref6 = -(pack_u2[node0]) + pack_u2[node1];
          const s_t gu_ref7 = -(pack_u2[node0]) + pack_u2[node2];
          const s_t gu_ref8 = -(pack_u2[node0]) + pack_u2[node3];
          const s_t idet = s_t(1) / det_lane0;
          const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
          const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
          const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
          const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
          const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
          const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
          const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
          const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
          const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
        const s_t weak_mat_tmp0 = -gu8;
        const s_t weak_mat_tmp1 = gu5*gu7;
        const s_t weak_mat_tmp2 = gu8 + s_t(1);
        const s_t weak_mat_tmp3 = gu4 + s_t(1);
        const s_t weak_mat_tmp4 = gu1*gu5 - gu2*weak_mat_tmp3;
        const s_t weak_mat_tmp5 = gu0 + s_t(1);
        const s_t weak_mat_tmp6 = gu2*gu3 - gu5*weak_mat_tmp5;
        const s_t weak_mat_tmp7 = gu1*gu3;
        const s_t weak_mat_tmp8 = weak_mat_tmp3*weak_mat_tmp5 - weak_mat_tmp7;
        const s_t weak_mat_tmp9 = gu6*weak_mat_tmp4 + gu7*weak_mat_tmp6 + weak_mat_tmp2*weak_mat_tmp8;
        const s_t weak_mat_tmp10 = sfem_rcbrt(weak_mat_tmp9);
        const s_t weak_mat_tmp11 = c1*pow_2(weak_mat_tmp10);
        const s_t weak_mat_tmp12 = pow_m1(weak_mat_tmp9);
        const s_t weak_mat_tmp13 = c2*weak_mat_tmp10*weak_mat_tmp12;
        const s_t weak_mat_tmp14 = s_t(2)*weak_mat_tmp13;
        const s_t weak_mat_tmp15 = s_t(2)*weak_mat_tmp11 + s_t(2)*weak_mat_tmp14;
        const s_t weak_mat_tmp16 = pow_2(gu1) + gu4*(gu4 + s_t(2)) + pow_2(gu7);
        const s_t weak_mat_tmp17 = pow_2(gu2) + pow_2(gu5) + gu8*(gu8 + s_t(2));
        const s_t weak_mat_tmp18 = weak_mat_tmp16 + weak_mat_tmp17;
        const s_t weak_mat_tmp19 = gu1*weak_mat_tmp5 + gu3*weak_mat_tmp3 + gu6*gu7;
        const s_t weak_mat_tmp20 = gu2*weak_mat_tmp5 + gu3*gu5 + gu6*weak_mat_tmp2;
        const s_t weak_mat_tmp21 = -weak_mat_tmp1 + weak_mat_tmp2*weak_mat_tmp3;
        const s_t weak_mat_tmp22 = gu1*weak_mat_tmp2 - gu2*gu7;
        const s_t weak_mat_tmp23 = -weak_mat_tmp4;
        const s_t weak_mat_tmp24 = -gu0*weak_mat_tmp21 + gu3*weak_mat_tmp22 - gu4*weak_mat_tmp2 + gu6*weak_mat_tmp23 - gu8 + weak_mat_tmp1;
        const s_t weak_mat_tmp25 = gu0*(gu0 + s_t(2)) + pow_2(gu3) + pow_2(gu6);
        const s_t weak_mat_tmp26 = weak_mat_tmp18 + weak_mat_tmp25;
        const s_t weak_mat_tmp27 = gu1*gu2 + gu5*weak_mat_tmp3 + gu7*weak_mat_tmp2;
        const s_t weak_mat_tmp28 = kappa*sfem_log1p(-weak_mat_tmp24) - (s_t(2) / s_t(3))*weak_mat_tmp11*weak_mat_tmp26 - (s_t(4) / s_t(3))*weak_mat_tmp13*(weak_mat_tmp16*weak_mat_tmp17 + weak_mat_tmp18*weak_mat_tmp25 - pow_2(weak_mat_tmp19) - pow_2(weak_mat_tmp20) + s_t(2)*weak_mat_tmp26 - pow_2(weak_mat_tmp27)) - weak_mat_tmp15*weak_mat_tmp24;
        const s_t weak_mat_tmp29 = weak_mat_tmp12*weak_mat_tmp28;
        const s_t weak_mat_tmp30 = weak_mat_tmp17 + weak_mat_tmp25;
        const s_t weak_mat_tmp31 = -s_t(2)*weak_mat_tmp11 + weak_mat_tmp12*weak_mat_tmp28 - s_t(4)*weak_mat_tmp13;
        const s_t weak_mat_tmp32 = weak_mat_tmp16 + weak_mat_tmp25;
        const s_t weak_mat_tmp33 = gu2*gu6;
        const s_t material0 = weak_mat_tmp14*(-gu1*weak_mat_tmp19 - gu2*weak_mat_tmp20 + weak_mat_tmp18*weak_mat_tmp5) - weak_mat_tmp15*(-gu0 + gu4*weak_mat_tmp2 - weak_mat_tmp0 - weak_mat_tmp1) + weak_mat_tmp21*weak_mat_tmp29;
        const s_t material1 = gu1*weak_mat_tmp15 + weak_mat_tmp14*(gu1*weak_mat_tmp30 - gu2*weak_mat_tmp27 - weak_mat_tmp19*weak_mat_tmp5) - weak_mat_tmp31*(gu3*weak_mat_tmp2 - gu5*gu6);
        const s_t material2 = gu2*weak_mat_tmp15 + weak_mat_tmp14*(-gu1*weak_mat_tmp27 + gu2*weak_mat_tmp32 - weak_mat_tmp20*weak_mat_tmp5) - weak_mat_tmp31*(-gu3*gu7 + gu6*weak_mat_tmp3);
        const s_t material3 = gu3*weak_mat_tmp15 + weak_mat_tmp14*(gu3*weak_mat_tmp18 - gu5*weak_mat_tmp20 - weak_mat_tmp19*weak_mat_tmp3) - weak_mat_tmp22*weak_mat_tmp31;
        const s_t material4 = weak_mat_tmp14*(-gu3*weak_mat_tmp19 - gu5*weak_mat_tmp27 + weak_mat_tmp3*weak_mat_tmp30) - weak_mat_tmp15*(gu0*weak_mat_tmp2 - gu4 + gu8 - weak_mat_tmp33) + weak_mat_tmp29*(weak_mat_tmp2*weak_mat_tmp5 - weak_mat_tmp33);
        const s_t material5 = gu5*weak_mat_tmp15 + weak_mat_tmp14*(-gu3*weak_mat_tmp20 + gu5*weak_mat_tmp32 - weak_mat_tmp27*weak_mat_tmp3) - weak_mat_tmp31*(-gu1*gu6 + gu7*weak_mat_tmp5);
        const s_t material6 = gu6*weak_mat_tmp15 + weak_mat_tmp14*(gu6*weak_mat_tmp18 - gu7*weak_mat_tmp19 - weak_mat_tmp2*weak_mat_tmp20) - weak_mat_tmp23*weak_mat_tmp31;
        const s_t material7 = gu7*weak_mat_tmp15 + weak_mat_tmp14*(-gu6*weak_mat_tmp19 + gu7*weak_mat_tmp30 - weak_mat_tmp2*weak_mat_tmp27) + weak_mat_tmp31*weak_mat_tmp6;
        const s_t material8 = weak_mat_tmp14*(-gu6*weak_mat_tmp20 - gu7*weak_mat_tmp27 + weak_mat_tmp2*weak_mat_tmp32) - weak_mat_tmp15*(gu0*weak_mat_tmp3 + gu4 + weak_mat_tmp0 - weak_mat_tmp7) + weak_mat_tmp29*weak_mat_tmp8;
        const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
        const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
        const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
        const s_t loperand3 = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
        const s_t loperand4 = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
        const s_t loperand5 = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
        const s_t loperand6 = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
        const s_t loperand7 = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
        const s_t loperand8 = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
          bout_data[0][lane] = -(loperand0) - loperand1 - loperand2;
          bout_data[1][lane] = -(loperand3) - loperand4 - loperand5;
          bout_data[2][lane] = -(loperand6) - loperand7 - loperand8;
          bout_data[3][lane] = loperand0;
          bout_data[4][lane] = loperand3;
          bout_data[5][lane] = loperand6;
          bout_data[6][lane] = loperand1;
          bout_data[7][lane] = loperand4;
          bout_data[8][lane] = loperand7;
          bout_data[9][lane] = loperand2;
          bout_data[10][lane] = loperand5;
          bout_data[11][lane] = loperand8;
          }
        }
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

extern "C" int modified_mooney_rivlin_tet4_gradient_packed_i_msoa(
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
        return modified_mooney_rivlin_tet4_gradient_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_tet4_gradient_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_gradient_packed_i_msoa", -1, (int)scalar_bytes);
}

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_gradient_packed_two_pass_i_msoa_impl(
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
  static constexpr int NS = 4;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];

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

      const geom_t *const RSTR pack_x = pk_coordinates + 0 * max_nodes_per_pack;
      const geom_t *const RSTR pack_y = pk_coordinates + 1 * max_nodes_per_pack;
      const geom_t *const RSTR pack_z = pk_coordinates + 2 * max_nodes_per_pack;
      const s_t *const RSTR pack_u0 = pk_u + 0 * max_nodes_per_pack;
      const s_t *const RSTR pack_u1 = pk_u + 1 * max_nodes_per_pack;
      const s_t *const RSTR pack_u2 = pk_u + 2 * max_nodes_per_pack;
      static constexpr int LANES = 64;
      for (ptrdiff_t evb = e_start; evb < e_end; evb += LANES) {
        const int ne = (int)MIN((ptrdiff_t)LANES, e_end - evb);
        const uint16_t *const RSTR nodes0 = elements[0] + evb;
        const uint16_t *const RSTR nodes1 = elements[1] + evb;
        const uint16_t *const RSTR nodes2 = elements[2] + evb;
        const uint16_t *const RSTR nodes3 = elements[3] + evb;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          #pragma omp simd
          for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t node0 = nodes0[lane];
          const ptrdiff_t node1 = nodes1[lane];
          const ptrdiff_t node2 = nodes2[lane];
          const ptrdiff_t node3 = nodes3[lane];
          geom_t jacobian_adj0;
          geom_t jacobian_adj1;
          geom_t jacobian_adj2;
          geom_t jacobian_adj3;
          geom_t jacobian_adj4;
          geom_t jacobian_adj5;
          geom_t jacobian_adj6;
          geom_t jacobian_adj7;
          geom_t jacobian_adj8;
          geom_t jacobian_det0;
          smesh::tet4_adjugate_and_det(pack_x[node0], pack_x[node1], pack_x[node2], pack_x[node3], pack_y[node0], pack_y[node1], pack_y[node2], pack_y[node3], pack_z[node0], pack_z[node1], pack_z[node2], pack_z[node3], &jacobian_adj0, &jacobian_adj1, &jacobian_adj2, &jacobian_adj3, &jacobian_adj4, &jacobian_adj5, &jacobian_adj6, &jacobian_adj7, &jacobian_adj8, &jacobian_det0);
          const s_t adj_lane0 = jacobian_adj0;
          const s_t adj_lane1 = jacobian_adj1;
          const s_t adj_lane2 = jacobian_adj2;
          const s_t adj_lane3 = jacobian_adj3;
          const s_t adj_lane4 = jacobian_adj4;
          const s_t adj_lane5 = jacobian_adj5;
          const s_t adj_lane6 = jacobian_adj6;
          const s_t adj_lane7 = jacobian_adj7;
          const s_t adj_lane8 = jacobian_adj8;
          const s_t det_lane0 = jacobian_det0;
          const s_t gu_ref0 = -(pack_u0[node0]) + pack_u0[node1];
          const s_t gu_ref1 = -(pack_u0[node0]) + pack_u0[node2];
          const s_t gu_ref2 = -(pack_u0[node0]) + pack_u0[node3];
          const s_t gu_ref3 = -(pack_u1[node0]) + pack_u1[node1];
          const s_t gu_ref4 = -(pack_u1[node0]) + pack_u1[node2];
          const s_t gu_ref5 = -(pack_u1[node0]) + pack_u1[node3];
          const s_t gu_ref6 = -(pack_u2[node0]) + pack_u2[node1];
          const s_t gu_ref7 = -(pack_u2[node0]) + pack_u2[node2];
          const s_t gu_ref8 = -(pack_u2[node0]) + pack_u2[node3];
          const s_t idet = s_t(1) / det_lane0;
          const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
          const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
          const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
          const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
          const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
          const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
          const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
          const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
          const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
        const s_t weak_mat_tmp0 = -gu8;
        const s_t weak_mat_tmp1 = gu5*gu7;
        const s_t weak_mat_tmp2 = gu8 + s_t(1);
        const s_t weak_mat_tmp3 = gu4 + s_t(1);
        const s_t weak_mat_tmp4 = gu1*gu5 - gu2*weak_mat_tmp3;
        const s_t weak_mat_tmp5 = gu0 + s_t(1);
        const s_t weak_mat_tmp6 = gu2*gu3 - gu5*weak_mat_tmp5;
        const s_t weak_mat_tmp7 = gu1*gu3;
        const s_t weak_mat_tmp8 = weak_mat_tmp3*weak_mat_tmp5 - weak_mat_tmp7;
        const s_t weak_mat_tmp9 = gu6*weak_mat_tmp4 + gu7*weak_mat_tmp6 + weak_mat_tmp2*weak_mat_tmp8;
        const s_t weak_mat_tmp10 = sfem_rcbrt(weak_mat_tmp9);
        const s_t weak_mat_tmp11 = c1*pow_2(weak_mat_tmp10);
        const s_t weak_mat_tmp12 = pow_m1(weak_mat_tmp9);
        const s_t weak_mat_tmp13 = c2*weak_mat_tmp10*weak_mat_tmp12;
        const s_t weak_mat_tmp14 = s_t(2)*weak_mat_tmp13;
        const s_t weak_mat_tmp15 = s_t(2)*weak_mat_tmp11 + s_t(2)*weak_mat_tmp14;
        const s_t weak_mat_tmp16 = pow_2(gu1) + gu4*(gu4 + s_t(2)) + pow_2(gu7);
        const s_t weak_mat_tmp17 = pow_2(gu2) + pow_2(gu5) + gu8*(gu8 + s_t(2));
        const s_t weak_mat_tmp18 = weak_mat_tmp16 + weak_mat_tmp17;
        const s_t weak_mat_tmp19 = gu1*weak_mat_tmp5 + gu3*weak_mat_tmp3 + gu6*gu7;
        const s_t weak_mat_tmp20 = gu2*weak_mat_tmp5 + gu3*gu5 + gu6*weak_mat_tmp2;
        const s_t weak_mat_tmp21 = -weak_mat_tmp1 + weak_mat_tmp2*weak_mat_tmp3;
        const s_t weak_mat_tmp22 = gu1*weak_mat_tmp2 - gu2*gu7;
        const s_t weak_mat_tmp23 = -weak_mat_tmp4;
        const s_t weak_mat_tmp24 = -gu0*weak_mat_tmp21 + gu3*weak_mat_tmp22 - gu4*weak_mat_tmp2 + gu6*weak_mat_tmp23 - gu8 + weak_mat_tmp1;
        const s_t weak_mat_tmp25 = gu0*(gu0 + s_t(2)) + pow_2(gu3) + pow_2(gu6);
        const s_t weak_mat_tmp26 = weak_mat_tmp18 + weak_mat_tmp25;
        const s_t weak_mat_tmp27 = gu1*gu2 + gu5*weak_mat_tmp3 + gu7*weak_mat_tmp2;
        const s_t weak_mat_tmp28 = kappa*sfem_log1p(-weak_mat_tmp24) - (s_t(2) / s_t(3))*weak_mat_tmp11*weak_mat_tmp26 - (s_t(4) / s_t(3))*weak_mat_tmp13*(weak_mat_tmp16*weak_mat_tmp17 + weak_mat_tmp18*weak_mat_tmp25 - pow_2(weak_mat_tmp19) - pow_2(weak_mat_tmp20) + s_t(2)*weak_mat_tmp26 - pow_2(weak_mat_tmp27)) - weak_mat_tmp15*weak_mat_tmp24;
        const s_t weak_mat_tmp29 = weak_mat_tmp12*weak_mat_tmp28;
        const s_t weak_mat_tmp30 = weak_mat_tmp17 + weak_mat_tmp25;
        const s_t weak_mat_tmp31 = -s_t(2)*weak_mat_tmp11 + weak_mat_tmp12*weak_mat_tmp28 - s_t(4)*weak_mat_tmp13;
        const s_t weak_mat_tmp32 = weak_mat_tmp16 + weak_mat_tmp25;
        const s_t weak_mat_tmp33 = gu2*gu6;
        const s_t material0 = weak_mat_tmp14*(-gu1*weak_mat_tmp19 - gu2*weak_mat_tmp20 + weak_mat_tmp18*weak_mat_tmp5) - weak_mat_tmp15*(-gu0 + gu4*weak_mat_tmp2 - weak_mat_tmp0 - weak_mat_tmp1) + weak_mat_tmp21*weak_mat_tmp29;
        const s_t material1 = gu1*weak_mat_tmp15 + weak_mat_tmp14*(gu1*weak_mat_tmp30 - gu2*weak_mat_tmp27 - weak_mat_tmp19*weak_mat_tmp5) - weak_mat_tmp31*(gu3*weak_mat_tmp2 - gu5*gu6);
        const s_t material2 = gu2*weak_mat_tmp15 + weak_mat_tmp14*(-gu1*weak_mat_tmp27 + gu2*weak_mat_tmp32 - weak_mat_tmp20*weak_mat_tmp5) - weak_mat_tmp31*(-gu3*gu7 + gu6*weak_mat_tmp3);
        const s_t material3 = gu3*weak_mat_tmp15 + weak_mat_tmp14*(gu3*weak_mat_tmp18 - gu5*weak_mat_tmp20 - weak_mat_tmp19*weak_mat_tmp3) - weak_mat_tmp22*weak_mat_tmp31;
        const s_t material4 = weak_mat_tmp14*(-gu3*weak_mat_tmp19 - gu5*weak_mat_tmp27 + weak_mat_tmp3*weak_mat_tmp30) - weak_mat_tmp15*(gu0*weak_mat_tmp2 - gu4 + gu8 - weak_mat_tmp33) + weak_mat_tmp29*(weak_mat_tmp2*weak_mat_tmp5 - weak_mat_tmp33);
        const s_t material5 = gu5*weak_mat_tmp15 + weak_mat_tmp14*(-gu3*weak_mat_tmp20 + gu5*weak_mat_tmp32 - weak_mat_tmp27*weak_mat_tmp3) - weak_mat_tmp31*(-gu1*gu6 + gu7*weak_mat_tmp5);
        const s_t material6 = gu6*weak_mat_tmp15 + weak_mat_tmp14*(gu6*weak_mat_tmp18 - gu7*weak_mat_tmp19 - weak_mat_tmp2*weak_mat_tmp20) - weak_mat_tmp23*weak_mat_tmp31;
        const s_t material7 = gu7*weak_mat_tmp15 + weak_mat_tmp14*(-gu6*weak_mat_tmp19 + gu7*weak_mat_tmp30 - weak_mat_tmp2*weak_mat_tmp27) + weak_mat_tmp31*weak_mat_tmp6;
        const s_t material8 = weak_mat_tmp14*(-gu6*weak_mat_tmp20 - gu7*weak_mat_tmp27 + weak_mat_tmp2*weak_mat_tmp32) - weak_mat_tmp15*(gu0*weak_mat_tmp3 + gu4 + weak_mat_tmp0 - weak_mat_tmp7) + weak_mat_tmp29*weak_mat_tmp8;
        const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
        const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
        const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
        const s_t loperand3 = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
        const s_t loperand4 = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
        const s_t loperand5 = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
        const s_t loperand6 = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
        const s_t loperand7 = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
        const s_t loperand8 = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
          bout_data[0][lane] = -(loperand0) - loperand1 - loperand2;
          bout_data[1][lane] = -(loperand3) - loperand4 - loperand5;
          bout_data[2][lane] = -(loperand6) - loperand7 - loperand8;
          bout_data[3][lane] = loperand0;
          bout_data[4][lane] = loperand3;
          bout_data[5][lane] = loperand6;
          bout_data[6][lane] = loperand1;
          bout_data[7][lane] = loperand4;
          bout_data[8][lane] = loperand7;
          bout_data[9][lane] = loperand2;
          bout_data[10][lane] = loperand5;
          bout_data[11][lane] = loperand8;
          }
        }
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

extern "C" int modified_mooney_rivlin_tet4_gradient_packed_two_pass_i_msoa(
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
        return modified_mooney_rivlin_tet4_gradient_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_tet4_gradient_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_gradient_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_gradient_macro_a_msoa_impl(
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
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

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
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS};
          modified_mooney_rivlin_d3_simplex_tet4_gradient_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bout_streams);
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

extern "C" int modified_mooney_rivlin_tet4_gradient_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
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
        return sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_gradient_a_msoa(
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
        return sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_tet4_apply_soa_diagnostics_data = {
  "modified_mooney_rivlin_tet4_apply_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  3,
  12,
  12,
  0,
  0,
  12,
  12,
  {927, 1292, 4, 0, 1, 0, 1, 0},
  {927, 1292, 4, 0, 1, 0, 1, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *modified_mooney_rivlin_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tet4_apply_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_apply_packed_i_msoa_impl(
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
  static constexpr int NS = 4;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];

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

      const geom_t *const RSTR pack_x = pk_coordinates + 0 * max_nodes_per_pack;
      const geom_t *const RSTR pack_y = pk_coordinates + 1 * max_nodes_per_pack;
      const geom_t *const RSTR pack_z = pk_coordinates + 2 * max_nodes_per_pack;
      const s_t *const RSTR pack_u0 = pk_u + 0 * max_nodes_per_pack;
      const s_t *const RSTR pack_u1 = pk_u + 1 * max_nodes_per_pack;
      const s_t *const RSTR pack_u2 = pk_u + 2 * max_nodes_per_pack;
      const s_t *const RSTR pack_h0 = pk_h + 0 * max_nodes_per_pack;
      const s_t *const RSTR pack_h1 = pk_h + 1 * max_nodes_per_pack;
      const s_t *const RSTR pack_h2 = pk_h + 2 * max_nodes_per_pack;
      static constexpr int LANES = 64;
      for (ptrdiff_t evb = e_start; evb < e_end; evb += LANES) {
        const int ne = (int)MIN((ptrdiff_t)LANES, e_end - evb);
        const uint16_t *const RSTR nodes0 = elements[0] + evb;
        const uint16_t *const RSTR nodes1 = elements[1] + evb;
        const uint16_t *const RSTR nodes2 = elements[2] + evb;
        const uint16_t *const RSTR nodes3 = elements[3] + evb;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          #pragma omp simd
          for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t node0 = nodes0[lane];
          const ptrdiff_t node1 = nodes1[lane];
          const ptrdiff_t node2 = nodes2[lane];
          const ptrdiff_t node3 = nodes3[lane];
          geom_t jacobian_adj0;
          geom_t jacobian_adj1;
          geom_t jacobian_adj2;
          geom_t jacobian_adj3;
          geom_t jacobian_adj4;
          geom_t jacobian_adj5;
          geom_t jacobian_adj6;
          geom_t jacobian_adj7;
          geom_t jacobian_adj8;
          geom_t jacobian_det0;
          smesh::tet4_adjugate_and_det(pack_x[node0], pack_x[node1], pack_x[node2], pack_x[node3], pack_y[node0], pack_y[node1], pack_y[node2], pack_y[node3], pack_z[node0], pack_z[node1], pack_z[node2], pack_z[node3], &jacobian_adj0, &jacobian_adj1, &jacobian_adj2, &jacobian_adj3, &jacobian_adj4, &jacobian_adj5, &jacobian_adj6, &jacobian_adj7, &jacobian_adj8, &jacobian_det0);
          const s_t adj_lane0 = jacobian_adj0;
          const s_t adj_lane1 = jacobian_adj1;
          const s_t adj_lane2 = jacobian_adj2;
          const s_t adj_lane3 = jacobian_adj3;
          const s_t adj_lane4 = jacobian_adj4;
          const s_t adj_lane5 = jacobian_adj5;
          const s_t adj_lane6 = jacobian_adj6;
          const s_t adj_lane7 = jacobian_adj7;
          const s_t adj_lane8 = jacobian_adj8;
          const s_t det_lane0 = jacobian_det0;
          const s_t gu_ref0 = -(pack_u0[node0]) + pack_u0[node1];
          const s_t grad_h_ref0 = -(pack_h0[node0]) + pack_h0[node1];
          const s_t gu_ref1 = -(pack_u0[node0]) + pack_u0[node2];
          const s_t grad_h_ref1 = -(pack_h0[node0]) + pack_h0[node2];
          const s_t gu_ref2 = -(pack_u0[node0]) + pack_u0[node3];
          const s_t grad_h_ref2 = -(pack_h0[node0]) + pack_h0[node3];
          const s_t gu_ref3 = -(pack_u1[node0]) + pack_u1[node1];
          const s_t grad_h_ref3 = -(pack_h1[node0]) + pack_h1[node1];
          const s_t gu_ref4 = -(pack_u1[node0]) + pack_u1[node2];
          const s_t grad_h_ref4 = -(pack_h1[node0]) + pack_h1[node2];
          const s_t gu_ref5 = -(pack_u1[node0]) + pack_u1[node3];
          const s_t grad_h_ref5 = -(pack_h1[node0]) + pack_h1[node3];
          const s_t gu_ref6 = -(pack_u2[node0]) + pack_u2[node1];
          const s_t grad_h_ref6 = -(pack_h2[node0]) + pack_h2[node1];
          const s_t gu_ref7 = -(pack_u2[node0]) + pack_u2[node2];
          const s_t grad_h_ref7 = -(pack_h2[node0]) + pack_h2[node2];
          const s_t gu_ref8 = -(pack_u2[node0]) + pack_u2[node3];
          const s_t grad_h_ref8 = -(pack_h2[node0]) + pack_h2[node3];
          const s_t idet = s_t(1) / det_lane0;
          const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
          const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
          const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
          const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
          const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
          const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
          const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
          const s_t trial_grad3 = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
          const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
          const s_t trial_grad4 = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
          const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
          const s_t trial_grad5 = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
          const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
          const s_t trial_grad6 = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
          const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
          const s_t trial_grad7 = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
          const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
          const s_t trial_grad8 = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
        const s_t weak_mat_tmp0 = gu5*gu7;
        const s_t weak_mat_tmp1 = gu4 + s_t(1);
        const s_t weak_mat_tmp2 = gu8 + s_t(1);
        const s_t weak_mat_tmp3 = weak_mat_tmp0 - weak_mat_tmp1*weak_mat_tmp2;
        const s_t weak_mat_tmp4 = -weak_mat_tmp3;
        const s_t weak_mat_tmp5 = gu1*gu3;
        const s_t weak_mat_tmp6 = gu2*gu6;
        const s_t weak_mat_tmp7 = gu0 + s_t(1);
        const s_t weak_mat_tmp8 = gu1*gu5*gu6 + gu2*gu3*gu7 - weak_mat_tmp0*weak_mat_tmp7 + weak_mat_tmp1*weak_mat_tmp2*weak_mat_tmp7 - weak_mat_tmp1*weak_mat_tmp6 - weak_mat_tmp2*weak_mat_tmp5;
        const s_t weak_mat_tmp9 = pow_m2(weak_mat_tmp8);
        const s_t weak_mat_tmp10 = kappa*weak_mat_tmp9;
        const s_t weak_mat_tmp11 = gu0*gu4;
        const s_t weak_mat_tmp12 = gu5*gu6;
        const s_t weak_mat_tmp13 = gu3*gu7;
        const s_t weak_mat_tmp14 = sfem_log1p(gu0*gu8 - gu0*weak_mat_tmp0 + gu0 + gu1*weak_mat_tmp12 + gu2*weak_mat_tmp13 + gu4*gu8 - gu4*weak_mat_tmp6 + gu4 + gu8*weak_mat_tmp11 - gu8*weak_mat_tmp5 + gu8 - weak_mat_tmp0 + weak_mat_tmp11 - weak_mat_tmp5 - weak_mat_tmp6);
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
        const s_t weak_mat_tmp26 = pow_2(gu3);
        const s_t weak_mat_tmp27 = pow_2(gu6);
        const s_t weak_mat_tmp28 = pow_2(weak_mat_tmp7);
        const s_t weak_mat_tmp29 = weak_mat_tmp26 + weak_mat_tmp27 + weak_mat_tmp28;
        const s_t weak_mat_tmp30 = pow_2(gu1);
        const s_t weak_mat_tmp31 = pow_2(gu7);
        const s_t weak_mat_tmp32 = pow_2(weak_mat_tmp1);
        const s_t weak_mat_tmp33 = weak_mat_tmp30 + weak_mat_tmp31 + weak_mat_tmp32;
        const s_t weak_mat_tmp34 = pow_2(gu2);
        const s_t weak_mat_tmp35 = pow_2(gu5);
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
        const s_t weak_mat_tmp49 = gu6*gu7;
        const s_t weak_mat_tmp50 = gu1*weak_mat_tmp7;
        const s_t weak_mat_tmp51 = gu3*weak_mat_tmp1;
        const s_t weak_mat_tmp52 = weak_mat_tmp49 + weak_mat_tmp50 + weak_mat_tmp51;
        const s_t weak_mat_tmp53 = s_t(2)*gu1;
        const s_t weak_mat_tmp54 = gu3*gu5;
        const s_t weak_mat_tmp55 = gu2*weak_mat_tmp7;
        const s_t weak_mat_tmp56 = gu6*weak_mat_tmp2;
        const s_t weak_mat_tmp57 = weak_mat_tmp54 + weak_mat_tmp55 + weak_mat_tmp56;
        const s_t weak_mat_tmp58 = s_t(2)*gu2;
        const s_t weak_mat_tmp59 = s_t(2)*weak_mat_tmp7;
        const s_t weak_mat_tmp60 = weak_mat_tmp17*weak_mat_tmp9;
        const s_t weak_mat_tmp61 = weak_mat_tmp60*(-weak_mat_tmp29*weak_mat_tmp59 + s_t(2)*weak_mat_tmp38*weak_mat_tmp7 - weak_mat_tmp52*weak_mat_tmp53 - weak_mat_tmp57*weak_mat_tmp58);
        const s_t weak_mat_tmp62 = ((s_t(7) / s_t(3)))*weak_mat_tmp0 - (s_t(7) / s_t(3))*weak_mat_tmp20;
        const s_t weak_mat_tmp63 = gu1*gu2;
        const s_t weak_mat_tmp64 = gu5*weak_mat_tmp1;
        const s_t weak_mat_tmp65 = gu7*weak_mat_tmp2;
        const s_t weak_mat_tmp66 = weak_mat_tmp63 + weak_mat_tmp64 + weak_mat_tmp65;
        const s_t weak_mat_tmp67 = -(s_t(1) / s_t(2))*pow_2(weak_mat_tmp29) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp33) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp37) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp38) - pow_2(weak_mat_tmp52) - pow_2(weak_mat_tmp57) - pow_2(weak_mat_tmp66);
        const s_t weak_mat_tmp68 = weak_mat_tmp17*weak_mat_tmp67/pow_3(weak_mat_tmp8);
        const s_t weak_mat_tmp69 = weak_mat_tmp48*weak_mat_tmp68;
        const s_t weak_mat_tmp70 = gu3*weak_mat_tmp2;
        const s_t weak_mat_tmp71 = -gu5*gu6 + weak_mat_tmp70;
        const s_t weak_mat_tmp72 = -weak_mat_tmp71;
        const s_t weak_mat_tmp73 = weak_mat_tmp15*weak_mat_tmp72;
        const s_t weak_mat_tmp74 = -(s_t(5) / s_t(3))*weak_mat_tmp12 + ((s_t(5) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp75 = weak_mat_tmp19*weak_mat_tmp21;
        const s_t weak_mat_tmp76 = gu1*weak_mat_tmp23;
        const s_t weak_mat_tmp77 = -(s_t(2) / s_t(3))*weak_mat_tmp12 + ((s_t(2) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp78 = weak_mat_tmp19*weak_mat_tmp24;
        const s_t weak_mat_tmp79 = weak_mat_tmp75*weak_mat_tmp76 + weak_mat_tmp77*weak_mat_tmp78;
        const s_t weak_mat_tmp80 = -(s_t(7) / s_t(3))*weak_mat_tmp12 + ((s_t(7) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp81 = s_t(2)*weak_mat_tmp49;
        const s_t weak_mat_tmp82 = s_t(2)*weak_mat_tmp51;
        const s_t weak_mat_tmp83 = -(s_t(4) / s_t(3))*weak_mat_tmp12 + ((s_t(4) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp84 = s_t(2)*gu1*weak_mat_tmp38 - weak_mat_tmp33*weak_mat_tmp53 - weak_mat_tmp52*weak_mat_tmp59 - weak_mat_tmp58*weak_mat_tmp66;
        const s_t weak_mat_tmp85 = weak_mat_tmp48*weak_mat_tmp60;
        const s_t weak_mat_tmp86 = weak_mat_tmp47*(-weak_mat_tmp81 - weak_mat_tmp82) + weak_mat_tmp61*weak_mat_tmp83 + weak_mat_tmp84*weak_mat_tmp85;
        const s_t weak_mat_tmp87 = gu6*weak_mat_tmp1;
        const s_t weak_mat_tmp88 = weak_mat_tmp13 - weak_mat_tmp87;
        const s_t weak_mat_tmp89 = weak_mat_tmp15*weak_mat_tmp88;
        const s_t weak_mat_tmp90 = -weak_mat_tmp88;
        const s_t weak_mat_tmp91 = ((s_t(5) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp92 = weak_mat_tmp23*weak_mat_tmp75;
        const s_t weak_mat_tmp93 = ((s_t(2) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp94 = gu2*weak_mat_tmp92 + weak_mat_tmp78*weak_mat_tmp93;
        const s_t weak_mat_tmp95 = ((s_t(7) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp96 = s_t(2)*weak_mat_tmp54;
        const s_t weak_mat_tmp97 = s_t(2)*weak_mat_tmp56;
        const s_t weak_mat_tmp98 = ((s_t(4) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp99 = s_t(2)*gu2*weak_mat_tmp38 - weak_mat_tmp37*weak_mat_tmp58 - weak_mat_tmp53*weak_mat_tmp66 - weak_mat_tmp57*weak_mat_tmp59;
        const s_t weak_mat_tmp100 = weak_mat_tmp47*(-weak_mat_tmp96 - weak_mat_tmp97) + weak_mat_tmp61*weak_mat_tmp98 + weak_mat_tmp85*weak_mat_tmp99;
        const s_t weak_mat_tmp101 = gu1*weak_mat_tmp2;
        const s_t weak_mat_tmp102 = -gu2*gu7 + weak_mat_tmp101;
        const s_t weak_mat_tmp103 = -weak_mat_tmp102;
        const s_t weak_mat_tmp104 = weak_mat_tmp103*weak_mat_tmp15;
        const s_t weak_mat_tmp105 = gu2*gu7;
        const s_t weak_mat_tmp106 = ((s_t(5) / s_t(3)))*weak_mat_tmp101 - (s_t(5) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp107 = ((s_t(2) / s_t(3)))*weak_mat_tmp101 - (s_t(2) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp108 = gu3*weak_mat_tmp92 + weak_mat_tmp107*weak_mat_tmp78;
        const s_t weak_mat_tmp109 = ((s_t(7) / s_t(3)))*weak_mat_tmp101 - (s_t(7) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp110 = gu5*weak_mat_tmp58;
        const s_t weak_mat_tmp111 = weak_mat_tmp1*weak_mat_tmp53;
        const s_t weak_mat_tmp112 = ((s_t(4) / s_t(3)))*weak_mat_tmp101 - (s_t(4) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp113 = s_t(2)*gu3;
        const s_t weak_mat_tmp114 = s_t(2)*gu5;
        const s_t weak_mat_tmp115 = s_t(2)*weak_mat_tmp1;
        const s_t weak_mat_tmp116 = s_t(2)*gu3*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp29 - weak_mat_tmp114*weak_mat_tmp57 - weak_mat_tmp115*weak_mat_tmp52;
        const s_t weak_mat_tmp117 = weak_mat_tmp112*weak_mat_tmp61 + weak_mat_tmp116*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp111);
        const s_t weak_mat_tmp118 = gu1*gu5;
        const s_t weak_mat_tmp119 = gu2*weak_mat_tmp1;
        const s_t weak_mat_tmp120 = weak_mat_tmp118 - weak_mat_tmp119;
        const s_t weak_mat_tmp121 = weak_mat_tmp120*weak_mat_tmp15;
        const s_t weak_mat_tmp122 = -weak_mat_tmp120;
        const s_t weak_mat_tmp123 = ((s_t(5) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp124 = ((s_t(2) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp125 = gu6*weak_mat_tmp92 + weak_mat_tmp124*weak_mat_tmp78;
        const s_t weak_mat_tmp126 = ((s_t(7) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp127 = gu7*weak_mat_tmp53;
        const s_t weak_mat_tmp128 = weak_mat_tmp2*weak_mat_tmp58;
        const s_t weak_mat_tmp129 = ((s_t(4) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp130 = s_t(2)*gu6;
        const s_t weak_mat_tmp131 = s_t(2)*gu7;
        const s_t weak_mat_tmp132 = s_t(2)*weak_mat_tmp2;
        const s_t weak_mat_tmp133 = s_t(2)*gu6*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp29 - weak_mat_tmp131*weak_mat_tmp52 - weak_mat_tmp132*weak_mat_tmp57;
        const s_t weak_mat_tmp134 = weak_mat_tmp129*weak_mat_tmp61 + weak_mat_tmp133*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp128);
        const s_t weak_mat_tmp135 = gu1*gu6;
        const s_t weak_mat_tmp136 = ((s_t(5) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp137 = ((s_t(2) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp138 = gu7*weak_mat_tmp23;
        const s_t weak_mat_tmp139 = ((s_t(2) / s_t(3)))*weak_mat_tmp38;
        const s_t weak_mat_tmp140 = weak_mat_tmp139*weak_mat_tmp18;
        const s_t weak_mat_tmp141 = weak_mat_tmp138*weak_mat_tmp140;
        const s_t weak_mat_tmp142 = gu5*weak_mat_tmp92 + weak_mat_tmp137*weak_mat_tmp78 + weak_mat_tmp141;
        const s_t weak_mat_tmp143 = ((s_t(7) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp144 = gu2*gu3;
        const s_t weak_mat_tmp145 = ((s_t(4) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp146 = s_t(2)*gu5*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp57 - weak_mat_tmp114*weak_mat_tmp37 - weak_mat_tmp115*weak_mat_tmp66;
        const s_t weak_mat_tmp147 = ((s_t(4) / s_t(3)))*weak_mat_tmp60*weak_mat_tmp67;
        const s_t weak_mat_tmp148 = gu7*weak_mat_tmp147;
        const s_t weak_mat_tmp149 = weak_mat_tmp145*weak_mat_tmp61 + weak_mat_tmp146*weak_mat_tmp85 + weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*gu5*weak_mat_tmp7 - s_t(2)*weak_mat_tmp144);
        const s_t weak_mat_tmp150 = gu7*weak_mat_tmp7;
        const s_t weak_mat_tmp151 = weak_mat_tmp135 - weak_mat_tmp150;
        const s_t weak_mat_tmp152 = -weak_mat_tmp151;
        const s_t weak_mat_tmp153 = kappa*weak_mat_tmp14;
        const s_t weak_mat_tmp154 = weak_mat_tmp153*weak_mat_tmp23;
        const s_t weak_mat_tmp155 = gu7*weak_mat_tmp154;
        const s_t weak_mat_tmp156 = weak_mat_tmp15*weak_mat_tmp151 - weak_mat_tmp155;
        const s_t weak_mat_tmp157 = ((s_t(5) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp158 = ((s_t(2) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp159 = weak_mat_tmp140*weak_mat_tmp23;
        const s_t weak_mat_tmp160 = gu5*weak_mat_tmp159;
        const s_t weak_mat_tmp161 = gu7*weak_mat_tmp92 + weak_mat_tmp158*weak_mat_tmp78 + weak_mat_tmp160;
        const s_t weak_mat_tmp162 = ((s_t(7) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp163 = ((s_t(4) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp164 = s_t(2)*gu7*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp52 - weak_mat_tmp131*weak_mat_tmp33 - weak_mat_tmp132*weak_mat_tmp66;
        const s_t weak_mat_tmp165 = gu5*weak_mat_tmp147;
        const s_t weak_mat_tmp166 = weak_mat_tmp163*weak_mat_tmp61 + weak_mat_tmp164*weak_mat_tmp85 + weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*gu7*weak_mat_tmp7 - s_t(2)*weak_mat_tmp135);
        const s_t weak_mat_tmp167 = gu5*weak_mat_tmp7;
        const s_t weak_mat_tmp168 = weak_mat_tmp144 - weak_mat_tmp167;
        const s_t weak_mat_tmp169 = -weak_mat_tmp168;
        const s_t weak_mat_tmp170 = gu5*weak_mat_tmp154;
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
        const s_t weak_mat_tmp214 = gu2*weak_mat_tmp23;
        const s_t weak_mat_tmp215 = weak_mat_tmp212*weak_mat_tmp93 + weak_mat_tmp213*weak_mat_tmp214;
        const s_t weak_mat_tmp216 = s_t(2)*weak_mat_tmp64;
        const s_t weak_mat_tmp217 = s_t(2)*weak_mat_tmp65;
        const s_t weak_mat_tmp218 = weak_mat_tmp60*weak_mat_tmp83;
        const s_t weak_mat_tmp219 = weak_mat_tmp209*weak_mat_tmp98 + weak_mat_tmp218*weak_mat_tmp99 + weak_mat_tmp47*(-weak_mat_tmp216 - weak_mat_tmp217);
        const s_t weak_mat_tmp220 = weak_mat_tmp168*weak_mat_tmp202;
        const s_t weak_mat_tmp221 = weak_mat_tmp138*weak_mat_tmp213 + weak_mat_tmp158*weak_mat_tmp212;
        const s_t weak_mat_tmp222 = gu6*weak_mat_tmp59;
        const s_t weak_mat_tmp223 = weak_mat_tmp163*weak_mat_tmp209 + weak_mat_tmp164*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp128 - weak_mat_tmp222);
        const s_t weak_mat_tmp224 = weak_mat_tmp186*weak_mat_tmp202;
        const s_t weak_mat_tmp225 = weak_mat_tmp213*weak_mat_tmp23;
        const s_t weak_mat_tmp226 = weak_mat_tmp1*weak_mat_tmp225 + weak_mat_tmp174*weak_mat_tmp212;
        const s_t weak_mat_tmp227 = gu3*weak_mat_tmp59;
        const s_t weak_mat_tmp228 = weak_mat_tmp180*weak_mat_tmp209 + weak_mat_tmp181*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp227);
        const s_t weak_mat_tmp229 = gu6*weak_mat_tmp159;
        const s_t weak_mat_tmp230 = gu5*weak_mat_tmp225 + weak_mat_tmp137*weak_mat_tmp212 - weak_mat_tmp229;
        const s_t weak_mat_tmp231 = gu6*weak_mat_tmp147;
        const s_t weak_mat_tmp232 = weak_mat_tmp145*weak_mat_tmp209 + weak_mat_tmp146*weak_mat_tmp218 - weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp118 - s_t(2)*weak_mat_tmp119);
        const s_t weak_mat_tmp233 = gu6*weak_mat_tmp154;
        const s_t weak_mat_tmp234 = weak_mat_tmp151*weak_mat_tmp202 + weak_mat_tmp233;
        const s_t weak_mat_tmp235 = gu6*weak_mat_tmp225 + weak_mat_tmp124*weak_mat_tmp212 - weak_mat_tmp160;
        const s_t weak_mat_tmp236 = weak_mat_tmp129*weak_mat_tmp209 + weak_mat_tmp133*weak_mat_tmp218 - weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp135 - s_t(2)*weak_mat_tmp150);
        const s_t weak_mat_tmp237 = weak_mat_tmp120*weak_mat_tmp202 + weak_mat_tmp170;
        const s_t weak_mat_tmp238 = gu3*weak_mat_tmp225 + weak_mat_tmp107*weak_mat_tmp212 + weak_mat_tmp177;
        const s_t weak_mat_tmp239 = weak_mat_tmp112*weak_mat_tmp209 + weak_mat_tmp116*weak_mat_tmp218 + weak_mat_tmp182 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp188 + s_t(4)*weak_mat_tmp5);
        const s_t weak_mat_tmp240 = weak_mat_tmp103*weak_mat_tmp202 - weak_mat_tmp185;
        const s_t weak_mat_tmp241 = gu3*weak_mat_tmp159;
        const s_t weak_mat_tmp242 = weak_mat_tmp175*weak_mat_tmp213 + weak_mat_tmp190*weak_mat_tmp212 + weak_mat_tmp241;
        const s_t weak_mat_tmp243 = gu3*weak_mat_tmp147;
        const s_t weak_mat_tmp244 = weak_mat_tmp194*weak_mat_tmp209 + weak_mat_tmp195*weak_mat_tmp218 + weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp101 - s_t(2)*weak_mat_tmp105);
        const s_t weak_mat_tmp245 = gu3*weak_mat_tmp154;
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
        const s_t weak_mat_tmp257 = gu5*weak_mat_tmp256 + weak_mat_tmp137*weak_mat_tmp254;
        const s_t weak_mat_tmp258 = weak_mat_tmp60*weak_mat_tmp98;
        const s_t weak_mat_tmp259 = weak_mat_tmp145*weak_mat_tmp251 + weak_mat_tmp146*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp111 - weak_mat_tmp227);
        const s_t weak_mat_tmp260 = weak_mat_tmp200*weak_mat_tmp247;
        const s_t weak_mat_tmp261 = weak_mat_tmp175*weak_mat_tmp255 + weak_mat_tmp190*weak_mat_tmp254;
        const s_t weak_mat_tmp262 = weak_mat_tmp194*weak_mat_tmp251 + weak_mat_tmp195*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp222);
        const s_t weak_mat_tmp263 = gu3*weak_mat_tmp23;
        const s_t weak_mat_tmp264 = weak_mat_tmp107*weak_mat_tmp254 - weak_mat_tmp141 + weak_mat_tmp255*weak_mat_tmp263;
        const s_t weak_mat_tmp265 = weak_mat_tmp112*weak_mat_tmp251 + weak_mat_tmp116*weak_mat_tmp258 - weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp144 - s_t(2)*weak_mat_tmp167);
        const s_t weak_mat_tmp266 = weak_mat_tmp103*weak_mat_tmp247 + weak_mat_tmp155;
        const s_t weak_mat_tmp267 = weak_mat_tmp138*weak_mat_tmp255 + weak_mat_tmp158*weak_mat_tmp254 - weak_mat_tmp241;
        const s_t weak_mat_tmp268 = weak_mat_tmp163*weak_mat_tmp251 + weak_mat_tmp164*weak_mat_tmp258 - weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*gu2*gu7 - s_t(2)*weak_mat_tmp101);
        const s_t weak_mat_tmp269 = weak_mat_tmp168*weak_mat_tmp247 + weak_mat_tmp245;
        const s_t weak_mat_tmp270 = gu6*weak_mat_tmp256 + weak_mat_tmp124*weak_mat_tmp254 + weak_mat_tmp191;
        const s_t weak_mat_tmp271 = weak_mat_tmp129*weak_mat_tmp251 + weak_mat_tmp133*weak_mat_tmp258 + weak_mat_tmp196 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp172 + s_t(4)*weak_mat_tmp6);
        const s_t weak_mat_tmp272 = weak_mat_tmp120*weak_mat_tmp247 - weak_mat_tmp199;
        const s_t weak_mat_tmp273 = weak_mat_tmp1*weak_mat_tmp256 + weak_mat_tmp174*weak_mat_tmp254 + weak_mat_tmp229;
        const s_t weak_mat_tmp274 = weak_mat_tmp180*weak_mat_tmp251 + weak_mat_tmp181*weak_mat_tmp258 + weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*gu2*weak_mat_tmp1 - s_t(2)*weak_mat_tmp118);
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
        const s_t weak_mat_tmp290 = gu5*weak_mat_tmp289 + weak_mat_tmp137*weak_mat_tmp287;
        const s_t weak_mat_tmp291 = s_t(2)*weak_mat_tmp55;
        const s_t weak_mat_tmp292 = weak_mat_tmp116*weak_mat_tmp60;
        const s_t weak_mat_tmp293 = weak_mat_tmp145*weak_mat_tmp292 + weak_mat_tmp146*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp291 - weak_mat_tmp97);
        const s_t weak_mat_tmp294 = weak_mat_tmp120*weak_mat_tmp276;
        const s_t weak_mat_tmp295 = gu6*weak_mat_tmp289 + weak_mat_tmp124*weak_mat_tmp287;
        const s_t weak_mat_tmp296 = weak_mat_tmp114*weak_mat_tmp2;
        const s_t weak_mat_tmp297 = gu7*weak_mat_tmp115;
        const s_t weak_mat_tmp298 = weak_mat_tmp129*weak_mat_tmp292 + weak_mat_tmp133*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp297);
        const s_t weak_mat_tmp299 = weak_mat_tmp186*weak_mat_tmp276;
        const s_t weak_mat_tmp300 = weak_mat_tmp1*weak_mat_tmp23;
        const s_t weak_mat_tmp301 = weak_mat_tmp174*weak_mat_tmp287 + weak_mat_tmp288*weak_mat_tmp300;
        const s_t weak_mat_tmp302 = s_t(2)*weak_mat_tmp50;
        const s_t weak_mat_tmp303 = weak_mat_tmp180*weak_mat_tmp292 + weak_mat_tmp181*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp302 - weak_mat_tmp81);
        const s_t weak_mat_tmp304 = gu2*weak_mat_tmp159;
        const s_t weak_mat_tmp305 = weak_mat_tmp138*weak_mat_tmp288 + weak_mat_tmp158*weak_mat_tmp287 - weak_mat_tmp304;
        const s_t weak_mat_tmp306 = gu2*weak_mat_tmp147;
        const s_t weak_mat_tmp307 = weak_mat_tmp163*weak_mat_tmp292 + weak_mat_tmp164*weak_mat_tmp284 - weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp13 - s_t(2)*weak_mat_tmp87);
        const s_t weak_mat_tmp308 = gu2*weak_mat_tmp154;
        const s_t weak_mat_tmp309 = weak_mat_tmp168*weak_mat_tmp276 + weak_mat_tmp308;
        const s_t weak_mat_tmp310 = weak_mat_tmp140*weak_mat_tmp76;
        const s_t weak_mat_tmp311 = weak_mat_tmp175*weak_mat_tmp288 + weak_mat_tmp190*weak_mat_tmp287 + weak_mat_tmp310;
        const s_t weak_mat_tmp312 = gu1*weak_mat_tmp147;
        const s_t weak_mat_tmp313 = weak_mat_tmp194*weak_mat_tmp292 + weak_mat_tmp195*weak_mat_tmp284 + weak_mat_tmp312 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp12 + s_t(4)*weak_mat_tmp70);
        const s_t weak_mat_tmp314 = gu1*weak_mat_tmp154;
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
        const s_t weak_mat_tmp326 = gu5*weak_mat_tmp23;
        const s_t weak_mat_tmp327 = weak_mat_tmp19*weak_mat_tmp300;
        const s_t weak_mat_tmp328 = weak_mat_tmp137*weak_mat_tmp327 + weak_mat_tmp325*weak_mat_tmp326;
        const s_t weak_mat_tmp329 = s_t(2)*weak_mat_tmp63;
        const s_t weak_mat_tmp330 = weak_mat_tmp180*weak_mat_tmp60;
        const s_t weak_mat_tmp331 = weak_mat_tmp145*weak_mat_tmp322 + weak_mat_tmp146*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp217 - weak_mat_tmp329);
        const s_t weak_mat_tmp332 = weak_mat_tmp168*weak_mat_tmp316;
        const s_t weak_mat_tmp333 = weak_mat_tmp138*weak_mat_tmp325 + weak_mat_tmp158*weak_mat_tmp327;
        const s_t weak_mat_tmp334 = gu6*weak_mat_tmp113;
        const s_t weak_mat_tmp335 = weak_mat_tmp163*weak_mat_tmp322 + weak_mat_tmp164*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp334);
        const s_t weak_mat_tmp336 = gu6*weak_mat_tmp23;
        const s_t weak_mat_tmp337 = weak_mat_tmp124*weak_mat_tmp327 + weak_mat_tmp304 + weak_mat_tmp325*weak_mat_tmp336;
        const s_t weak_mat_tmp338 = weak_mat_tmp129*weak_mat_tmp322 + weak_mat_tmp133*weak_mat_tmp330 + weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*gu6*weak_mat_tmp1 - s_t(2)*weak_mat_tmp13);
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
        const s_t weak_mat_tmp359 = weak_mat_tmp129*weak_mat_tmp350 + weak_mat_tmp133*weak_mat_tmp356 - weak_mat_tmp312 + weak_mat_tmp47*(s_t(4)*gu5*gu6 - s_t(2)*weak_mat_tmp70);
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
        const s_t material0 = trial_grad0*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp22*weak_mat_tmp24 + weak_mat_tmp25*weak_mat_tmp40) + c2*(weak_mat_tmp47*(weak_mat_tmp43 + weak_mat_tmp46) + s_t(2)*weak_mat_tmp48*weak_mat_tmp61 + weak_mat_tmp62*weak_mat_tmp69) + weak_mat_tmp10*pow_2(weak_mat_tmp4) + weak_mat_tmp16*weak_mat_tmp3) + trial_grad1*(c1*(weak_mat_tmp40*weak_mat_tmp74 + weak_mat_tmp79) + c2*(weak_mat_tmp69*weak_mat_tmp80 + weak_mat_tmp86) + weak_mat_tmp16*weak_mat_tmp71 + weak_mat_tmp73) + trial_grad2*(c1*(weak_mat_tmp40*weak_mat_tmp91 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp69*weak_mat_tmp95) + weak_mat_tmp16*weak_mat_tmp90 + weak_mat_tmp89) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp40 + weak_mat_tmp108) + c2*(weak_mat_tmp109*weak_mat_tmp69 + weak_mat_tmp117) + weak_mat_tmp102*weak_mat_tmp16 + weak_mat_tmp104) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp40 + weak_mat_tmp178) + c2*(weak_mat_tmp179*weak_mat_tmp69 + weak_mat_tmp183) + weak_mat_tmp16*weak_mat_tmp184 + weak_mat_tmp187) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp40 + weak_mat_tmp142) + c2*(weak_mat_tmp143*weak_mat_tmp69 + weak_mat_tmp149) + weak_mat_tmp152*weak_mat_tmp16 + weak_mat_tmp156) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp40 + weak_mat_tmp125) + c2*(weak_mat_tmp126*weak_mat_tmp69 + weak_mat_tmp134) + weak_mat_tmp121 + weak_mat_tmp122*weak_mat_tmp16) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp40 + weak_mat_tmp161) + c2*(weak_mat_tmp162*weak_mat_tmp69 + weak_mat_tmp166) + weak_mat_tmp16*weak_mat_tmp169 + weak_mat_tmp171) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp40 + weak_mat_tmp192) + c2*(weak_mat_tmp193*weak_mat_tmp69 + weak_mat_tmp197) + weak_mat_tmp16*weak_mat_tmp198 + weak_mat_tmp201);
        const s_t material1 = trial_grad0*(c1*(weak_mat_tmp205*weak_mat_tmp25 + weak_mat_tmp79) + c2*(weak_mat_tmp210*weak_mat_tmp62 + weak_mat_tmp86) + weak_mat_tmp203*weak_mat_tmp3 + weak_mat_tmp73) + trial_grad1*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp204*weak_mat_tmp76 + weak_mat_tmp205*weak_mat_tmp74) + c2*(s_t(2)*weak_mat_tmp209*weak_mat_tmp83 + weak_mat_tmp210*weak_mat_tmp80 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp43)) + weak_mat_tmp10*pow_2(weak_mat_tmp72) + weak_mat_tmp203*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp205*weak_mat_tmp91 + weak_mat_tmp215) + c2*(weak_mat_tmp210*weak_mat_tmp95 + weak_mat_tmp219) + weak_mat_tmp203*weak_mat_tmp90 + weak_mat_tmp211) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp205 + weak_mat_tmp238) + c2*(weak_mat_tmp109*weak_mat_tmp210 + weak_mat_tmp239) + weak_mat_tmp102*weak_mat_tmp203 + weak_mat_tmp240) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp205 + weak_mat_tmp226) + c2*(weak_mat_tmp179*weak_mat_tmp210 + weak_mat_tmp228) + weak_mat_tmp184*weak_mat_tmp203 + weak_mat_tmp224) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp205 + weak_mat_tmp230) + c2*(weak_mat_tmp143*weak_mat_tmp210 + weak_mat_tmp232) + weak_mat_tmp152*weak_mat_tmp203 + weak_mat_tmp234) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp205 + weak_mat_tmp235) + c2*(weak_mat_tmp126*weak_mat_tmp210 + weak_mat_tmp236) + weak_mat_tmp122*weak_mat_tmp203 + weak_mat_tmp237) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp205 + weak_mat_tmp221) + c2*(weak_mat_tmp162*weak_mat_tmp210 + weak_mat_tmp223) + weak_mat_tmp169*weak_mat_tmp203 + weak_mat_tmp220) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp205 + weak_mat_tmp242) + c2*(weak_mat_tmp193*weak_mat_tmp210 + weak_mat_tmp244) + weak_mat_tmp198*weak_mat_tmp203 + weak_mat_tmp246);
        const s_t material2 = trial_grad0*(c1*(weak_mat_tmp25*weak_mat_tmp250 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp252*weak_mat_tmp62) + weak_mat_tmp248*weak_mat_tmp3 + weak_mat_tmp89) + trial_grad1*(c1*(weak_mat_tmp215 + weak_mat_tmp250*weak_mat_tmp74) + c2*(weak_mat_tmp219 + weak_mat_tmp252*weak_mat_tmp80) + weak_mat_tmp211 + weak_mat_tmp248*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp214*weak_mat_tmp249 + weak_mat_tmp250*weak_mat_tmp91) + c2*(s_t(2)*weak_mat_tmp251*weak_mat_tmp98 + weak_mat_tmp252*weak_mat_tmp95 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp46)) + weak_mat_tmp10*pow_2(weak_mat_tmp88) + weak_mat_tmp248*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp250 + weak_mat_tmp264) + c2*(weak_mat_tmp109*weak_mat_tmp252 + weak_mat_tmp265) + weak_mat_tmp102*weak_mat_tmp248 + weak_mat_tmp266) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp250 + weak_mat_tmp273) + c2*(weak_mat_tmp179*weak_mat_tmp252 + weak_mat_tmp274) + weak_mat_tmp184*weak_mat_tmp248 + weak_mat_tmp275) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp250 + weak_mat_tmp257) + c2*(weak_mat_tmp143*weak_mat_tmp252 + weak_mat_tmp259) + weak_mat_tmp152*weak_mat_tmp248 + weak_mat_tmp253) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp250 + weak_mat_tmp270) + c2*(weak_mat_tmp126*weak_mat_tmp252 + weak_mat_tmp271) + weak_mat_tmp122*weak_mat_tmp248 + weak_mat_tmp272) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp250 + weak_mat_tmp267) + c2*(weak_mat_tmp162*weak_mat_tmp252 + weak_mat_tmp268) + weak_mat_tmp169*weak_mat_tmp248 + weak_mat_tmp269) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp250 + weak_mat_tmp261) + c2*(weak_mat_tmp193*weak_mat_tmp252 + weak_mat_tmp262) + weak_mat_tmp198*weak_mat_tmp248 + weak_mat_tmp260);
        const s_t material3 = trial_grad0*(c1*(weak_mat_tmp108 + weak_mat_tmp25*weak_mat_tmp279) + c2*(weak_mat_tmp117 + weak_mat_tmp285*weak_mat_tmp62) + weak_mat_tmp104 + weak_mat_tmp277*weak_mat_tmp3) + trial_grad1*(c1*(weak_mat_tmp238 + weak_mat_tmp279*weak_mat_tmp74) + c2*(weak_mat_tmp239 + weak_mat_tmp285*weak_mat_tmp80) + weak_mat_tmp240 + weak_mat_tmp277*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp264 + weak_mat_tmp279*weak_mat_tmp91) + c2*(weak_mat_tmp265 + weak_mat_tmp285*weak_mat_tmp95) + weak_mat_tmp266 + weak_mat_tmp277*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp279 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp263*weak_mat_tmp278) + c2*(weak_mat_tmp109*weak_mat_tmp285 + s_t(2)*weak_mat_tmp116*weak_mat_tmp284 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp283)) + weak_mat_tmp10*pow_2(weak_mat_tmp103) + weak_mat_tmp102*weak_mat_tmp277) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp279 + weak_mat_tmp301) + c2*(weak_mat_tmp179*weak_mat_tmp285 + weak_mat_tmp303) + weak_mat_tmp184*weak_mat_tmp277 + weak_mat_tmp299) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp279 + weak_mat_tmp290) + c2*(weak_mat_tmp143*weak_mat_tmp285 + weak_mat_tmp293) + weak_mat_tmp152*weak_mat_tmp277 + weak_mat_tmp286) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp279 + weak_mat_tmp295) + c2*(weak_mat_tmp126*weak_mat_tmp285 + weak_mat_tmp298) + weak_mat_tmp122*weak_mat_tmp277 + weak_mat_tmp294) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp279 + weak_mat_tmp305) + c2*(weak_mat_tmp162*weak_mat_tmp285 + weak_mat_tmp307) + weak_mat_tmp169*weak_mat_tmp277 + weak_mat_tmp309) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp279 + weak_mat_tmp311) + c2*(weak_mat_tmp193*weak_mat_tmp285 + weak_mat_tmp313) + weak_mat_tmp198*weak_mat_tmp277 + weak_mat_tmp315);
        const s_t material4 = trial_grad0*(c1*(weak_mat_tmp178 + weak_mat_tmp25*weak_mat_tmp319) + c2*(weak_mat_tmp183 + weak_mat_tmp323*weak_mat_tmp62) + weak_mat_tmp187 + weak_mat_tmp3*weak_mat_tmp317) + trial_grad1*(c1*(weak_mat_tmp226 + weak_mat_tmp319*weak_mat_tmp74) + c2*(weak_mat_tmp228 + weak_mat_tmp323*weak_mat_tmp80) + weak_mat_tmp224 + weak_mat_tmp317*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp273 + weak_mat_tmp319*weak_mat_tmp91) + c2*(weak_mat_tmp274 + weak_mat_tmp323*weak_mat_tmp95) + weak_mat_tmp275 + weak_mat_tmp317*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp319 + weak_mat_tmp301) + c2*(weak_mat_tmp109*weak_mat_tmp323 + weak_mat_tmp303) + weak_mat_tmp102*weak_mat_tmp317 + weak_mat_tmp299) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp319 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp300*weak_mat_tmp318) + c2*(weak_mat_tmp179*weak_mat_tmp323 + s_t(2)*weak_mat_tmp180*weak_mat_tmp322 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp186) + weak_mat_tmp184*weak_mat_tmp317) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp319 + weak_mat_tmp328) + c2*(weak_mat_tmp143*weak_mat_tmp323 + weak_mat_tmp331) + weak_mat_tmp152*weak_mat_tmp317 + weak_mat_tmp324) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp319 + weak_mat_tmp337) + c2*(weak_mat_tmp126*weak_mat_tmp323 + weak_mat_tmp338) + weak_mat_tmp122*weak_mat_tmp317 + weak_mat_tmp339) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp319 + weak_mat_tmp333) + c2*(weak_mat_tmp162*weak_mat_tmp323 + weak_mat_tmp335) + weak_mat_tmp169*weak_mat_tmp317 + weak_mat_tmp332) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp319 + weak_mat_tmp341) + c2*(weak_mat_tmp193*weak_mat_tmp323 + weak_mat_tmp343) + weak_mat_tmp198*weak_mat_tmp317 + weak_mat_tmp345);
        const s_t material5 = trial_grad0*(c1*(weak_mat_tmp142 + weak_mat_tmp25*weak_mat_tmp349) + c2*(weak_mat_tmp149 + weak_mat_tmp351*weak_mat_tmp62) + weak_mat_tmp156 + weak_mat_tmp3*weak_mat_tmp347) + trial_grad1*(c1*(weak_mat_tmp230 + weak_mat_tmp349*weak_mat_tmp74) + c2*(weak_mat_tmp232 + weak_mat_tmp351*weak_mat_tmp80) + weak_mat_tmp234 + weak_mat_tmp347*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp257 + weak_mat_tmp349*weak_mat_tmp91) + c2*(weak_mat_tmp259 + weak_mat_tmp351*weak_mat_tmp95) + weak_mat_tmp253 + weak_mat_tmp347*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp349 + weak_mat_tmp290) + c2*(weak_mat_tmp109*weak_mat_tmp351 + weak_mat_tmp293) + weak_mat_tmp102*weak_mat_tmp347 + weak_mat_tmp286) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp349 + weak_mat_tmp328) + c2*(weak_mat_tmp179*weak_mat_tmp351 + weak_mat_tmp331) + weak_mat_tmp184*weak_mat_tmp347 + weak_mat_tmp324) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp349 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp326*weak_mat_tmp348) + c2*(weak_mat_tmp143*weak_mat_tmp351 + s_t(2)*weak_mat_tmp145*weak_mat_tmp350 + weak_mat_tmp47*(weak_mat_tmp283 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp151) + weak_mat_tmp152*weak_mat_tmp347) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp349 + weak_mat_tmp358) + c2*(weak_mat_tmp126*weak_mat_tmp351 + weak_mat_tmp359) + weak_mat_tmp122*weak_mat_tmp347 + weak_mat_tmp360) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp349 + weak_mat_tmp361) + c2*(weak_mat_tmp162*weak_mat_tmp351 + weak_mat_tmp362) + weak_mat_tmp169*weak_mat_tmp347 + weak_mat_tmp363) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp349 + weak_mat_tmp355) + c2*(weak_mat_tmp193*weak_mat_tmp351 + weak_mat_tmp357) + weak_mat_tmp198*weak_mat_tmp347 + weak_mat_tmp352);
        const s_t material6 = trial_grad0*(c1*(weak_mat_tmp125 + weak_mat_tmp25*weak_mat_tmp367) + c2*(weak_mat_tmp134 + weak_mat_tmp371*weak_mat_tmp62) + weak_mat_tmp121 + weak_mat_tmp3*weak_mat_tmp365) + trial_grad1*(c1*(weak_mat_tmp235 + weak_mat_tmp367*weak_mat_tmp74) + c2*(weak_mat_tmp236 + weak_mat_tmp371*weak_mat_tmp80) + weak_mat_tmp237 + weak_mat_tmp365*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp270 + weak_mat_tmp367*weak_mat_tmp91) + c2*(weak_mat_tmp271 + weak_mat_tmp371*weak_mat_tmp95) + weak_mat_tmp272 + weak_mat_tmp365*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp367 + weak_mat_tmp295) + c2*(weak_mat_tmp109*weak_mat_tmp371 + weak_mat_tmp298) + weak_mat_tmp102*weak_mat_tmp365 + weak_mat_tmp294) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp367 + weak_mat_tmp337) + c2*(weak_mat_tmp179*weak_mat_tmp371 + weak_mat_tmp338) + weak_mat_tmp184*weak_mat_tmp365 + weak_mat_tmp339) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp367 + weak_mat_tmp358) + c2*(weak_mat_tmp143*weak_mat_tmp371 + weak_mat_tmp359) + weak_mat_tmp152*weak_mat_tmp365 + weak_mat_tmp360) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp367 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp336*weak_mat_tmp366) + c2*(weak_mat_tmp126*weak_mat_tmp371 + s_t(2)*weak_mat_tmp133*weak_mat_tmp370 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp369)) + weak_mat_tmp10*pow_2(weak_mat_tmp120) + weak_mat_tmp122*weak_mat_tmp365) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp367 + weak_mat_tmp375) + c2*(weak_mat_tmp162*weak_mat_tmp371 + weak_mat_tmp377) + weak_mat_tmp169*weak_mat_tmp365 + weak_mat_tmp372) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp367 + weak_mat_tmp379) + c2*(weak_mat_tmp193*weak_mat_tmp371 + weak_mat_tmp380) + weak_mat_tmp198*weak_mat_tmp365 + weak_mat_tmp378);
        const s_t material7 = trial_grad0*(c1*(weak_mat_tmp161 + weak_mat_tmp25*weak_mat_tmp384) + c2*(weak_mat_tmp166 + weak_mat_tmp387*weak_mat_tmp62) + weak_mat_tmp171 + weak_mat_tmp3*weak_mat_tmp382) + trial_grad1*(c1*(weak_mat_tmp221 + weak_mat_tmp384*weak_mat_tmp74) + c2*(weak_mat_tmp223 + weak_mat_tmp387*weak_mat_tmp80) + weak_mat_tmp220 + weak_mat_tmp382*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp267 + weak_mat_tmp384*weak_mat_tmp91) + c2*(weak_mat_tmp268 + weak_mat_tmp387*weak_mat_tmp95) + weak_mat_tmp269 + weak_mat_tmp382*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp384 + weak_mat_tmp305) + c2*(weak_mat_tmp109*weak_mat_tmp387 + weak_mat_tmp307) + weak_mat_tmp102*weak_mat_tmp382 + weak_mat_tmp309) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp384 + weak_mat_tmp333) + c2*(weak_mat_tmp179*weak_mat_tmp387 + weak_mat_tmp335) + weak_mat_tmp184*weak_mat_tmp382 + weak_mat_tmp332) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp384 + weak_mat_tmp361) + c2*(weak_mat_tmp143*weak_mat_tmp387 + weak_mat_tmp362) + weak_mat_tmp152*weak_mat_tmp382 + weak_mat_tmp363) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp384 + weak_mat_tmp375) + c2*(weak_mat_tmp126*weak_mat_tmp387 + weak_mat_tmp377) + weak_mat_tmp122*weak_mat_tmp382 + weak_mat_tmp372) + trial_grad7*(c1*(s_t(4)*weak_mat_tmp138*weak_mat_tmp383 + weak_mat_tmp157*weak_mat_tmp384 + weak_mat_tmp19) + c2*(weak_mat_tmp162*weak_mat_tmp387 + s_t(2)*weak_mat_tmp164*weak_mat_tmp386 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp168) + weak_mat_tmp169*weak_mat_tmp382) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp384 + weak_mat_tmp389) + c2*(weak_mat_tmp193*weak_mat_tmp387 + weak_mat_tmp391) + weak_mat_tmp198*weak_mat_tmp382 + weak_mat_tmp388);
        const s_t material8 = trial_grad0*(c1*(weak_mat_tmp192 + weak_mat_tmp25*weak_mat_tmp393) + c2*(weak_mat_tmp197 + weak_mat_tmp394*weak_mat_tmp62) + weak_mat_tmp201 + weak_mat_tmp3*weak_mat_tmp392) + trial_grad1*(c1*(weak_mat_tmp242 + weak_mat_tmp393*weak_mat_tmp74) + c2*(weak_mat_tmp244 + weak_mat_tmp394*weak_mat_tmp80) + weak_mat_tmp246 + weak_mat_tmp392*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp261 + weak_mat_tmp393*weak_mat_tmp91) + c2*(weak_mat_tmp262 + weak_mat_tmp394*weak_mat_tmp95) + weak_mat_tmp260 + weak_mat_tmp392*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp393 + weak_mat_tmp311) + c2*(weak_mat_tmp109*weak_mat_tmp394 + weak_mat_tmp313) + weak_mat_tmp102*weak_mat_tmp392 + weak_mat_tmp315) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp393 + weak_mat_tmp341) + c2*(weak_mat_tmp179*weak_mat_tmp394 + weak_mat_tmp343) + weak_mat_tmp184*weak_mat_tmp392 + weak_mat_tmp345) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp393 + weak_mat_tmp355) + c2*(weak_mat_tmp143*weak_mat_tmp394 + weak_mat_tmp357) + weak_mat_tmp152*weak_mat_tmp392 + weak_mat_tmp352) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp393 + weak_mat_tmp379) + c2*(weak_mat_tmp126*weak_mat_tmp394 + weak_mat_tmp380) + weak_mat_tmp122*weak_mat_tmp392 + weak_mat_tmp378) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp393 + weak_mat_tmp389) + c2*(weak_mat_tmp162*weak_mat_tmp394 + weak_mat_tmp391) + weak_mat_tmp169*weak_mat_tmp392 + weak_mat_tmp388) + trial_grad8*(c1*(s_t(4)*weak_mat_tmp176*weak_mat_tmp190 + weak_mat_tmp189*weak_mat_tmp393 + weak_mat_tmp19) + c2*(weak_mat_tmp193*weak_mat_tmp394 + s_t(2)*weak_mat_tmp195*weak_mat_tmp390 + weak_mat_tmp47*(weak_mat_tmp369 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp200) + weak_mat_tmp198*weak_mat_tmp392);
        const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
        const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
        const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
        const s_t loperand3 = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
        const s_t loperand4 = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
        const s_t loperand5 = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
        const s_t loperand6 = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
        const s_t loperand7 = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
        const s_t loperand8 = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
          bout_data[0][lane] = -(loperand0) - loperand1 - loperand2;
          bout_data[1][lane] = -(loperand3) - loperand4 - loperand5;
          bout_data[2][lane] = -(loperand6) - loperand7 - loperand8;
          bout_data[3][lane] = loperand0;
          bout_data[4][lane] = loperand3;
          bout_data[5][lane] = loperand6;
          bout_data[6][lane] = loperand1;
          bout_data[7][lane] = loperand4;
          bout_data[8][lane] = loperand7;
          bout_data[9][lane] = loperand2;
          bout_data[10][lane] = loperand5;
          bout_data[11][lane] = loperand8;
          }
        }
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

extern "C" int modified_mooney_rivlin_tet4_apply_packed_i_msoa_team(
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
        return modified_mooney_rivlin_tet4_apply_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_tet4_apply_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_packed_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_apply_packed_i_msoa(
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
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_packed_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_tet4_apply_packed_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

template <typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa_impl(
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
  static constexpr int NS = 4;

  const geom_t *const RSTR x = points[0];
  const geom_t *const RSTR y = points[1];
  const geom_t *const RSTR z = points[2];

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

      const geom_t *const RSTR pack_x = pk_coordinates + 0 * max_nodes_per_pack;
      const geom_t *const RSTR pack_y = pk_coordinates + 1 * max_nodes_per_pack;
      const geom_t *const RSTR pack_z = pk_coordinates + 2 * max_nodes_per_pack;
      const s_t *const RSTR pack_u0 = pk_u + 0 * max_nodes_per_pack;
      const s_t *const RSTR pack_u1 = pk_u + 1 * max_nodes_per_pack;
      const s_t *const RSTR pack_u2 = pk_u + 2 * max_nodes_per_pack;
      const s_t *const RSTR pack_h0 = pk_h + 0 * max_nodes_per_pack;
      const s_t *const RSTR pack_h1 = pk_h + 1 * max_nodes_per_pack;
      const s_t *const RSTR pack_h2 = pk_h + 2 * max_nodes_per_pack;
      static constexpr int LANES = 64;
      for (ptrdiff_t evb = e_start; evb < e_end; evb += LANES) {
        const int ne = (int)MIN((ptrdiff_t)LANES, e_end - evb);
        const uint16_t *const RSTR nodes0 = elements[0] + evb;
        const uint16_t *const RSTR nodes1 = elements[1] + evb;
        const uint16_t *const RSTR nodes2 = elements[2] + evb;
        const uint16_t *const RSTR nodes3 = elements[3] + evb;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          #pragma omp simd
          for (int lane = 0; lane < ne; ++lane) {
          const ptrdiff_t node0 = nodes0[lane];
          const ptrdiff_t node1 = nodes1[lane];
          const ptrdiff_t node2 = nodes2[lane];
          const ptrdiff_t node3 = nodes3[lane];
          geom_t jacobian_adj0;
          geom_t jacobian_adj1;
          geom_t jacobian_adj2;
          geom_t jacobian_adj3;
          geom_t jacobian_adj4;
          geom_t jacobian_adj5;
          geom_t jacobian_adj6;
          geom_t jacobian_adj7;
          geom_t jacobian_adj8;
          geom_t jacobian_det0;
          smesh::tet4_adjugate_and_det(pack_x[node0], pack_x[node1], pack_x[node2], pack_x[node3], pack_y[node0], pack_y[node1], pack_y[node2], pack_y[node3], pack_z[node0], pack_z[node1], pack_z[node2], pack_z[node3], &jacobian_adj0, &jacobian_adj1, &jacobian_adj2, &jacobian_adj3, &jacobian_adj4, &jacobian_adj5, &jacobian_adj6, &jacobian_adj7, &jacobian_adj8, &jacobian_det0);
          const s_t adj_lane0 = jacobian_adj0;
          const s_t adj_lane1 = jacobian_adj1;
          const s_t adj_lane2 = jacobian_adj2;
          const s_t adj_lane3 = jacobian_adj3;
          const s_t adj_lane4 = jacobian_adj4;
          const s_t adj_lane5 = jacobian_adj5;
          const s_t adj_lane6 = jacobian_adj6;
          const s_t adj_lane7 = jacobian_adj7;
          const s_t adj_lane8 = jacobian_adj8;
          const s_t det_lane0 = jacobian_det0;
          const s_t gu_ref0 = -(pack_u0[node0]) + pack_u0[node1];
          const s_t grad_h_ref0 = -(pack_h0[node0]) + pack_h0[node1];
          const s_t gu_ref1 = -(pack_u0[node0]) + pack_u0[node2];
          const s_t grad_h_ref1 = -(pack_h0[node0]) + pack_h0[node2];
          const s_t gu_ref2 = -(pack_u0[node0]) + pack_u0[node3];
          const s_t grad_h_ref2 = -(pack_h0[node0]) + pack_h0[node3];
          const s_t gu_ref3 = -(pack_u1[node0]) + pack_u1[node1];
          const s_t grad_h_ref3 = -(pack_h1[node0]) + pack_h1[node1];
          const s_t gu_ref4 = -(pack_u1[node0]) + pack_u1[node2];
          const s_t grad_h_ref4 = -(pack_h1[node0]) + pack_h1[node2];
          const s_t gu_ref5 = -(pack_u1[node0]) + pack_u1[node3];
          const s_t grad_h_ref5 = -(pack_h1[node0]) + pack_h1[node3];
          const s_t gu_ref6 = -(pack_u2[node0]) + pack_u2[node1];
          const s_t grad_h_ref6 = -(pack_h2[node0]) + pack_h2[node1];
          const s_t gu_ref7 = -(pack_u2[node0]) + pack_u2[node2];
          const s_t grad_h_ref7 = -(pack_h2[node0]) + pack_h2[node2];
          const s_t gu_ref8 = -(pack_u2[node0]) + pack_u2[node3];
          const s_t grad_h_ref8 = -(pack_h2[node0]) + pack_h2[node3];
          const s_t idet = s_t(1) / det_lane0;
          const s_t gu0 = (gu_ref0 * adj_lane0 + gu_ref1 * adj_lane3 + gu_ref2 * adj_lane6) * idet;
          const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
          const s_t gu1 = (gu_ref0 * adj_lane1 + gu_ref1 * adj_lane4 + gu_ref2 * adj_lane7) * idet;
          const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
          const s_t gu2 = (gu_ref0 * adj_lane2 + gu_ref1 * adj_lane5 + gu_ref2 * adj_lane8) * idet;
          const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
          const s_t gu3 = (gu_ref3 * adj_lane0 + gu_ref4 * adj_lane3 + gu_ref5 * adj_lane6) * idet;
          const s_t trial_grad3 = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
          const s_t gu4 = (gu_ref3 * adj_lane1 + gu_ref4 * adj_lane4 + gu_ref5 * adj_lane7) * idet;
          const s_t trial_grad4 = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
          const s_t gu5 = (gu_ref3 * adj_lane2 + gu_ref4 * adj_lane5 + gu_ref5 * adj_lane8) * idet;
          const s_t trial_grad5 = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
          const s_t gu6 = (gu_ref6 * adj_lane0 + gu_ref7 * adj_lane3 + gu_ref8 * adj_lane6) * idet;
          const s_t trial_grad6 = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
          const s_t gu7 = (gu_ref6 * adj_lane1 + gu_ref7 * adj_lane4 + gu_ref8 * adj_lane7) * idet;
          const s_t trial_grad7 = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
          const s_t gu8 = (gu_ref6 * adj_lane2 + gu_ref7 * adj_lane5 + gu_ref8 * adj_lane8) * idet;
          const s_t trial_grad8 = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
        const s_t weak_mat_tmp0 = gu5*gu7;
        const s_t weak_mat_tmp1 = gu4 + s_t(1);
        const s_t weak_mat_tmp2 = gu8 + s_t(1);
        const s_t weak_mat_tmp3 = weak_mat_tmp0 - weak_mat_tmp1*weak_mat_tmp2;
        const s_t weak_mat_tmp4 = -weak_mat_tmp3;
        const s_t weak_mat_tmp5 = gu1*gu3;
        const s_t weak_mat_tmp6 = gu2*gu6;
        const s_t weak_mat_tmp7 = gu0 + s_t(1);
        const s_t weak_mat_tmp8 = gu1*gu5*gu6 + gu2*gu3*gu7 - weak_mat_tmp0*weak_mat_tmp7 + weak_mat_tmp1*weak_mat_tmp2*weak_mat_tmp7 - weak_mat_tmp1*weak_mat_tmp6 - weak_mat_tmp2*weak_mat_tmp5;
        const s_t weak_mat_tmp9 = pow_m2(weak_mat_tmp8);
        const s_t weak_mat_tmp10 = kappa*weak_mat_tmp9;
        const s_t weak_mat_tmp11 = gu0*gu4;
        const s_t weak_mat_tmp12 = gu5*gu6;
        const s_t weak_mat_tmp13 = gu3*gu7;
        const s_t weak_mat_tmp14 = sfem_log1p(gu0*gu8 - gu0*weak_mat_tmp0 + gu0 + gu1*weak_mat_tmp12 + gu2*weak_mat_tmp13 + gu4*gu8 - gu4*weak_mat_tmp6 + gu4 + gu8*weak_mat_tmp11 - gu8*weak_mat_tmp5 + gu8 - weak_mat_tmp0 + weak_mat_tmp11 - weak_mat_tmp5 - weak_mat_tmp6);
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
        const s_t weak_mat_tmp26 = pow_2(gu3);
        const s_t weak_mat_tmp27 = pow_2(gu6);
        const s_t weak_mat_tmp28 = pow_2(weak_mat_tmp7);
        const s_t weak_mat_tmp29 = weak_mat_tmp26 + weak_mat_tmp27 + weak_mat_tmp28;
        const s_t weak_mat_tmp30 = pow_2(gu1);
        const s_t weak_mat_tmp31 = pow_2(gu7);
        const s_t weak_mat_tmp32 = pow_2(weak_mat_tmp1);
        const s_t weak_mat_tmp33 = weak_mat_tmp30 + weak_mat_tmp31 + weak_mat_tmp32;
        const s_t weak_mat_tmp34 = pow_2(gu2);
        const s_t weak_mat_tmp35 = pow_2(gu5);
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
        const s_t weak_mat_tmp49 = gu6*gu7;
        const s_t weak_mat_tmp50 = gu1*weak_mat_tmp7;
        const s_t weak_mat_tmp51 = gu3*weak_mat_tmp1;
        const s_t weak_mat_tmp52 = weak_mat_tmp49 + weak_mat_tmp50 + weak_mat_tmp51;
        const s_t weak_mat_tmp53 = s_t(2)*gu1;
        const s_t weak_mat_tmp54 = gu3*gu5;
        const s_t weak_mat_tmp55 = gu2*weak_mat_tmp7;
        const s_t weak_mat_tmp56 = gu6*weak_mat_tmp2;
        const s_t weak_mat_tmp57 = weak_mat_tmp54 + weak_mat_tmp55 + weak_mat_tmp56;
        const s_t weak_mat_tmp58 = s_t(2)*gu2;
        const s_t weak_mat_tmp59 = s_t(2)*weak_mat_tmp7;
        const s_t weak_mat_tmp60 = weak_mat_tmp17*weak_mat_tmp9;
        const s_t weak_mat_tmp61 = weak_mat_tmp60*(-weak_mat_tmp29*weak_mat_tmp59 + s_t(2)*weak_mat_tmp38*weak_mat_tmp7 - weak_mat_tmp52*weak_mat_tmp53 - weak_mat_tmp57*weak_mat_tmp58);
        const s_t weak_mat_tmp62 = ((s_t(7) / s_t(3)))*weak_mat_tmp0 - (s_t(7) / s_t(3))*weak_mat_tmp20;
        const s_t weak_mat_tmp63 = gu1*gu2;
        const s_t weak_mat_tmp64 = gu5*weak_mat_tmp1;
        const s_t weak_mat_tmp65 = gu7*weak_mat_tmp2;
        const s_t weak_mat_tmp66 = weak_mat_tmp63 + weak_mat_tmp64 + weak_mat_tmp65;
        const s_t weak_mat_tmp67 = -(s_t(1) / s_t(2))*pow_2(weak_mat_tmp29) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp33) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp37) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp38) - pow_2(weak_mat_tmp52) - pow_2(weak_mat_tmp57) - pow_2(weak_mat_tmp66);
        const s_t weak_mat_tmp68 = weak_mat_tmp17*weak_mat_tmp67/pow_3(weak_mat_tmp8);
        const s_t weak_mat_tmp69 = weak_mat_tmp48*weak_mat_tmp68;
        const s_t weak_mat_tmp70 = gu3*weak_mat_tmp2;
        const s_t weak_mat_tmp71 = -gu5*gu6 + weak_mat_tmp70;
        const s_t weak_mat_tmp72 = -weak_mat_tmp71;
        const s_t weak_mat_tmp73 = weak_mat_tmp15*weak_mat_tmp72;
        const s_t weak_mat_tmp74 = -(s_t(5) / s_t(3))*weak_mat_tmp12 + ((s_t(5) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp75 = weak_mat_tmp19*weak_mat_tmp21;
        const s_t weak_mat_tmp76 = gu1*weak_mat_tmp23;
        const s_t weak_mat_tmp77 = -(s_t(2) / s_t(3))*weak_mat_tmp12 + ((s_t(2) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp78 = weak_mat_tmp19*weak_mat_tmp24;
        const s_t weak_mat_tmp79 = weak_mat_tmp75*weak_mat_tmp76 + weak_mat_tmp77*weak_mat_tmp78;
        const s_t weak_mat_tmp80 = -(s_t(7) / s_t(3))*weak_mat_tmp12 + ((s_t(7) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp81 = s_t(2)*weak_mat_tmp49;
        const s_t weak_mat_tmp82 = s_t(2)*weak_mat_tmp51;
        const s_t weak_mat_tmp83 = -(s_t(4) / s_t(3))*weak_mat_tmp12 + ((s_t(4) / s_t(3)))*weak_mat_tmp70;
        const s_t weak_mat_tmp84 = s_t(2)*gu1*weak_mat_tmp38 - weak_mat_tmp33*weak_mat_tmp53 - weak_mat_tmp52*weak_mat_tmp59 - weak_mat_tmp58*weak_mat_tmp66;
        const s_t weak_mat_tmp85 = weak_mat_tmp48*weak_mat_tmp60;
        const s_t weak_mat_tmp86 = weak_mat_tmp47*(-weak_mat_tmp81 - weak_mat_tmp82) + weak_mat_tmp61*weak_mat_tmp83 + weak_mat_tmp84*weak_mat_tmp85;
        const s_t weak_mat_tmp87 = gu6*weak_mat_tmp1;
        const s_t weak_mat_tmp88 = weak_mat_tmp13 - weak_mat_tmp87;
        const s_t weak_mat_tmp89 = weak_mat_tmp15*weak_mat_tmp88;
        const s_t weak_mat_tmp90 = -weak_mat_tmp88;
        const s_t weak_mat_tmp91 = ((s_t(5) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp92 = weak_mat_tmp23*weak_mat_tmp75;
        const s_t weak_mat_tmp93 = ((s_t(2) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp94 = gu2*weak_mat_tmp92 + weak_mat_tmp78*weak_mat_tmp93;
        const s_t weak_mat_tmp95 = ((s_t(7) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp96 = s_t(2)*weak_mat_tmp54;
        const s_t weak_mat_tmp97 = s_t(2)*weak_mat_tmp56;
        const s_t weak_mat_tmp98 = ((s_t(4) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp13;
        const s_t weak_mat_tmp99 = s_t(2)*gu2*weak_mat_tmp38 - weak_mat_tmp37*weak_mat_tmp58 - weak_mat_tmp53*weak_mat_tmp66 - weak_mat_tmp57*weak_mat_tmp59;
        const s_t weak_mat_tmp100 = weak_mat_tmp47*(-weak_mat_tmp96 - weak_mat_tmp97) + weak_mat_tmp61*weak_mat_tmp98 + weak_mat_tmp85*weak_mat_tmp99;
        const s_t weak_mat_tmp101 = gu1*weak_mat_tmp2;
        const s_t weak_mat_tmp102 = -gu2*gu7 + weak_mat_tmp101;
        const s_t weak_mat_tmp103 = -weak_mat_tmp102;
        const s_t weak_mat_tmp104 = weak_mat_tmp103*weak_mat_tmp15;
        const s_t weak_mat_tmp105 = gu2*gu7;
        const s_t weak_mat_tmp106 = ((s_t(5) / s_t(3)))*weak_mat_tmp101 - (s_t(5) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp107 = ((s_t(2) / s_t(3)))*weak_mat_tmp101 - (s_t(2) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp108 = gu3*weak_mat_tmp92 + weak_mat_tmp107*weak_mat_tmp78;
        const s_t weak_mat_tmp109 = ((s_t(7) / s_t(3)))*weak_mat_tmp101 - (s_t(7) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp110 = gu5*weak_mat_tmp58;
        const s_t weak_mat_tmp111 = weak_mat_tmp1*weak_mat_tmp53;
        const s_t weak_mat_tmp112 = ((s_t(4) / s_t(3)))*weak_mat_tmp101 - (s_t(4) / s_t(3))*weak_mat_tmp105;
        const s_t weak_mat_tmp113 = s_t(2)*gu3;
        const s_t weak_mat_tmp114 = s_t(2)*gu5;
        const s_t weak_mat_tmp115 = s_t(2)*weak_mat_tmp1;
        const s_t weak_mat_tmp116 = s_t(2)*gu3*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp29 - weak_mat_tmp114*weak_mat_tmp57 - weak_mat_tmp115*weak_mat_tmp52;
        const s_t weak_mat_tmp117 = weak_mat_tmp112*weak_mat_tmp61 + weak_mat_tmp116*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp111);
        const s_t weak_mat_tmp118 = gu1*gu5;
        const s_t weak_mat_tmp119 = gu2*weak_mat_tmp1;
        const s_t weak_mat_tmp120 = weak_mat_tmp118 - weak_mat_tmp119;
        const s_t weak_mat_tmp121 = weak_mat_tmp120*weak_mat_tmp15;
        const s_t weak_mat_tmp122 = -weak_mat_tmp120;
        const s_t weak_mat_tmp123 = ((s_t(5) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp124 = ((s_t(2) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp125 = gu6*weak_mat_tmp92 + weak_mat_tmp124*weak_mat_tmp78;
        const s_t weak_mat_tmp126 = ((s_t(7) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp127 = gu7*weak_mat_tmp53;
        const s_t weak_mat_tmp128 = weak_mat_tmp2*weak_mat_tmp58;
        const s_t weak_mat_tmp129 = ((s_t(4) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp118;
        const s_t weak_mat_tmp130 = s_t(2)*gu6;
        const s_t weak_mat_tmp131 = s_t(2)*gu7;
        const s_t weak_mat_tmp132 = s_t(2)*weak_mat_tmp2;
        const s_t weak_mat_tmp133 = s_t(2)*gu6*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp29 - weak_mat_tmp131*weak_mat_tmp52 - weak_mat_tmp132*weak_mat_tmp57;
        const s_t weak_mat_tmp134 = weak_mat_tmp129*weak_mat_tmp61 + weak_mat_tmp133*weak_mat_tmp85 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp128);
        const s_t weak_mat_tmp135 = gu1*gu6;
        const s_t weak_mat_tmp136 = ((s_t(5) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp137 = ((s_t(2) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp138 = gu7*weak_mat_tmp23;
        const s_t weak_mat_tmp139 = ((s_t(2) / s_t(3)))*weak_mat_tmp38;
        const s_t weak_mat_tmp140 = weak_mat_tmp139*weak_mat_tmp18;
        const s_t weak_mat_tmp141 = weak_mat_tmp138*weak_mat_tmp140;
        const s_t weak_mat_tmp142 = gu5*weak_mat_tmp92 + weak_mat_tmp137*weak_mat_tmp78 + weak_mat_tmp141;
        const s_t weak_mat_tmp143 = ((s_t(7) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp144 = gu2*gu3;
        const s_t weak_mat_tmp145 = ((s_t(4) / s_t(3)))*gu7*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp135;
        const s_t weak_mat_tmp146 = s_t(2)*gu5*weak_mat_tmp38 - weak_mat_tmp113*weak_mat_tmp57 - weak_mat_tmp114*weak_mat_tmp37 - weak_mat_tmp115*weak_mat_tmp66;
        const s_t weak_mat_tmp147 = ((s_t(4) / s_t(3)))*weak_mat_tmp60*weak_mat_tmp67;
        const s_t weak_mat_tmp148 = gu7*weak_mat_tmp147;
        const s_t weak_mat_tmp149 = weak_mat_tmp145*weak_mat_tmp61 + weak_mat_tmp146*weak_mat_tmp85 + weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*gu5*weak_mat_tmp7 - s_t(2)*weak_mat_tmp144);
        const s_t weak_mat_tmp150 = gu7*weak_mat_tmp7;
        const s_t weak_mat_tmp151 = weak_mat_tmp135 - weak_mat_tmp150;
        const s_t weak_mat_tmp152 = -weak_mat_tmp151;
        const s_t weak_mat_tmp153 = kappa*weak_mat_tmp14;
        const s_t weak_mat_tmp154 = weak_mat_tmp153*weak_mat_tmp23;
        const s_t weak_mat_tmp155 = gu7*weak_mat_tmp154;
        const s_t weak_mat_tmp156 = weak_mat_tmp15*weak_mat_tmp151 - weak_mat_tmp155;
        const s_t weak_mat_tmp157 = ((s_t(5) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(5) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp158 = ((s_t(2) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(2) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp159 = weak_mat_tmp140*weak_mat_tmp23;
        const s_t weak_mat_tmp160 = gu5*weak_mat_tmp159;
        const s_t weak_mat_tmp161 = gu7*weak_mat_tmp92 + weak_mat_tmp158*weak_mat_tmp78 + weak_mat_tmp160;
        const s_t weak_mat_tmp162 = ((s_t(7) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(7) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp163 = ((s_t(4) / s_t(3)))*gu5*weak_mat_tmp7 - (s_t(4) / s_t(3))*weak_mat_tmp144;
        const s_t weak_mat_tmp164 = s_t(2)*gu7*weak_mat_tmp38 - weak_mat_tmp130*weak_mat_tmp52 - weak_mat_tmp131*weak_mat_tmp33 - weak_mat_tmp132*weak_mat_tmp66;
        const s_t weak_mat_tmp165 = gu5*weak_mat_tmp147;
        const s_t weak_mat_tmp166 = weak_mat_tmp163*weak_mat_tmp61 + weak_mat_tmp164*weak_mat_tmp85 + weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*gu7*weak_mat_tmp7 - s_t(2)*weak_mat_tmp135);
        const s_t weak_mat_tmp167 = gu5*weak_mat_tmp7;
        const s_t weak_mat_tmp168 = weak_mat_tmp144 - weak_mat_tmp167;
        const s_t weak_mat_tmp169 = -weak_mat_tmp168;
        const s_t weak_mat_tmp170 = gu5*weak_mat_tmp154;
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
        const s_t weak_mat_tmp214 = gu2*weak_mat_tmp23;
        const s_t weak_mat_tmp215 = weak_mat_tmp212*weak_mat_tmp93 + weak_mat_tmp213*weak_mat_tmp214;
        const s_t weak_mat_tmp216 = s_t(2)*weak_mat_tmp64;
        const s_t weak_mat_tmp217 = s_t(2)*weak_mat_tmp65;
        const s_t weak_mat_tmp218 = weak_mat_tmp60*weak_mat_tmp83;
        const s_t weak_mat_tmp219 = weak_mat_tmp209*weak_mat_tmp98 + weak_mat_tmp218*weak_mat_tmp99 + weak_mat_tmp47*(-weak_mat_tmp216 - weak_mat_tmp217);
        const s_t weak_mat_tmp220 = weak_mat_tmp168*weak_mat_tmp202;
        const s_t weak_mat_tmp221 = weak_mat_tmp138*weak_mat_tmp213 + weak_mat_tmp158*weak_mat_tmp212;
        const s_t weak_mat_tmp222 = gu6*weak_mat_tmp59;
        const s_t weak_mat_tmp223 = weak_mat_tmp163*weak_mat_tmp209 + weak_mat_tmp164*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp128 - weak_mat_tmp222);
        const s_t weak_mat_tmp224 = weak_mat_tmp186*weak_mat_tmp202;
        const s_t weak_mat_tmp225 = weak_mat_tmp213*weak_mat_tmp23;
        const s_t weak_mat_tmp226 = weak_mat_tmp1*weak_mat_tmp225 + weak_mat_tmp174*weak_mat_tmp212;
        const s_t weak_mat_tmp227 = gu3*weak_mat_tmp59;
        const s_t weak_mat_tmp228 = weak_mat_tmp180*weak_mat_tmp209 + weak_mat_tmp181*weak_mat_tmp218 + weak_mat_tmp47*(-weak_mat_tmp110 - weak_mat_tmp227);
        const s_t weak_mat_tmp229 = gu6*weak_mat_tmp159;
        const s_t weak_mat_tmp230 = gu5*weak_mat_tmp225 + weak_mat_tmp137*weak_mat_tmp212 - weak_mat_tmp229;
        const s_t weak_mat_tmp231 = gu6*weak_mat_tmp147;
        const s_t weak_mat_tmp232 = weak_mat_tmp145*weak_mat_tmp209 + weak_mat_tmp146*weak_mat_tmp218 - weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp118 - s_t(2)*weak_mat_tmp119);
        const s_t weak_mat_tmp233 = gu6*weak_mat_tmp154;
        const s_t weak_mat_tmp234 = weak_mat_tmp151*weak_mat_tmp202 + weak_mat_tmp233;
        const s_t weak_mat_tmp235 = gu6*weak_mat_tmp225 + weak_mat_tmp124*weak_mat_tmp212 - weak_mat_tmp160;
        const s_t weak_mat_tmp236 = weak_mat_tmp129*weak_mat_tmp209 + weak_mat_tmp133*weak_mat_tmp218 - weak_mat_tmp165 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp135 - s_t(2)*weak_mat_tmp150);
        const s_t weak_mat_tmp237 = weak_mat_tmp120*weak_mat_tmp202 + weak_mat_tmp170;
        const s_t weak_mat_tmp238 = gu3*weak_mat_tmp225 + weak_mat_tmp107*weak_mat_tmp212 + weak_mat_tmp177;
        const s_t weak_mat_tmp239 = weak_mat_tmp112*weak_mat_tmp209 + weak_mat_tmp116*weak_mat_tmp218 + weak_mat_tmp182 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp188 + s_t(4)*weak_mat_tmp5);
        const s_t weak_mat_tmp240 = weak_mat_tmp103*weak_mat_tmp202 - weak_mat_tmp185;
        const s_t weak_mat_tmp241 = gu3*weak_mat_tmp159;
        const s_t weak_mat_tmp242 = weak_mat_tmp175*weak_mat_tmp213 + weak_mat_tmp190*weak_mat_tmp212 + weak_mat_tmp241;
        const s_t weak_mat_tmp243 = gu3*weak_mat_tmp147;
        const s_t weak_mat_tmp244 = weak_mat_tmp194*weak_mat_tmp209 + weak_mat_tmp195*weak_mat_tmp218 + weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp101 - s_t(2)*weak_mat_tmp105);
        const s_t weak_mat_tmp245 = gu3*weak_mat_tmp154;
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
        const s_t weak_mat_tmp257 = gu5*weak_mat_tmp256 + weak_mat_tmp137*weak_mat_tmp254;
        const s_t weak_mat_tmp258 = weak_mat_tmp60*weak_mat_tmp98;
        const s_t weak_mat_tmp259 = weak_mat_tmp145*weak_mat_tmp251 + weak_mat_tmp146*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp111 - weak_mat_tmp227);
        const s_t weak_mat_tmp260 = weak_mat_tmp200*weak_mat_tmp247;
        const s_t weak_mat_tmp261 = weak_mat_tmp175*weak_mat_tmp255 + weak_mat_tmp190*weak_mat_tmp254;
        const s_t weak_mat_tmp262 = weak_mat_tmp194*weak_mat_tmp251 + weak_mat_tmp195*weak_mat_tmp258 + weak_mat_tmp47*(-weak_mat_tmp127 - weak_mat_tmp222);
        const s_t weak_mat_tmp263 = gu3*weak_mat_tmp23;
        const s_t weak_mat_tmp264 = weak_mat_tmp107*weak_mat_tmp254 - weak_mat_tmp141 + weak_mat_tmp255*weak_mat_tmp263;
        const s_t weak_mat_tmp265 = weak_mat_tmp112*weak_mat_tmp251 + weak_mat_tmp116*weak_mat_tmp258 - weak_mat_tmp148 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp144 - s_t(2)*weak_mat_tmp167);
        const s_t weak_mat_tmp266 = weak_mat_tmp103*weak_mat_tmp247 + weak_mat_tmp155;
        const s_t weak_mat_tmp267 = weak_mat_tmp138*weak_mat_tmp255 + weak_mat_tmp158*weak_mat_tmp254 - weak_mat_tmp241;
        const s_t weak_mat_tmp268 = weak_mat_tmp163*weak_mat_tmp251 + weak_mat_tmp164*weak_mat_tmp258 - weak_mat_tmp243 + weak_mat_tmp47*(s_t(4)*gu2*gu7 - s_t(2)*weak_mat_tmp101);
        const s_t weak_mat_tmp269 = weak_mat_tmp168*weak_mat_tmp247 + weak_mat_tmp245;
        const s_t weak_mat_tmp270 = gu6*weak_mat_tmp256 + weak_mat_tmp124*weak_mat_tmp254 + weak_mat_tmp191;
        const s_t weak_mat_tmp271 = weak_mat_tmp129*weak_mat_tmp251 + weak_mat_tmp133*weak_mat_tmp258 + weak_mat_tmp196 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp172 + s_t(4)*weak_mat_tmp6);
        const s_t weak_mat_tmp272 = weak_mat_tmp120*weak_mat_tmp247 - weak_mat_tmp199;
        const s_t weak_mat_tmp273 = weak_mat_tmp1*weak_mat_tmp256 + weak_mat_tmp174*weak_mat_tmp254 + weak_mat_tmp229;
        const s_t weak_mat_tmp274 = weak_mat_tmp180*weak_mat_tmp251 + weak_mat_tmp181*weak_mat_tmp258 + weak_mat_tmp231 + weak_mat_tmp47*(s_t(4)*gu2*weak_mat_tmp1 - s_t(2)*weak_mat_tmp118);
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
        const s_t weak_mat_tmp290 = gu5*weak_mat_tmp289 + weak_mat_tmp137*weak_mat_tmp287;
        const s_t weak_mat_tmp291 = s_t(2)*weak_mat_tmp55;
        const s_t weak_mat_tmp292 = weak_mat_tmp116*weak_mat_tmp60;
        const s_t weak_mat_tmp293 = weak_mat_tmp145*weak_mat_tmp292 + weak_mat_tmp146*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp291 - weak_mat_tmp97);
        const s_t weak_mat_tmp294 = weak_mat_tmp120*weak_mat_tmp276;
        const s_t weak_mat_tmp295 = gu6*weak_mat_tmp289 + weak_mat_tmp124*weak_mat_tmp287;
        const s_t weak_mat_tmp296 = weak_mat_tmp114*weak_mat_tmp2;
        const s_t weak_mat_tmp297 = gu7*weak_mat_tmp115;
        const s_t weak_mat_tmp298 = weak_mat_tmp129*weak_mat_tmp292 + weak_mat_tmp133*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp297);
        const s_t weak_mat_tmp299 = weak_mat_tmp186*weak_mat_tmp276;
        const s_t weak_mat_tmp300 = weak_mat_tmp1*weak_mat_tmp23;
        const s_t weak_mat_tmp301 = weak_mat_tmp174*weak_mat_tmp287 + weak_mat_tmp288*weak_mat_tmp300;
        const s_t weak_mat_tmp302 = s_t(2)*weak_mat_tmp50;
        const s_t weak_mat_tmp303 = weak_mat_tmp180*weak_mat_tmp292 + weak_mat_tmp181*weak_mat_tmp284 + weak_mat_tmp47*(-weak_mat_tmp302 - weak_mat_tmp81);
        const s_t weak_mat_tmp304 = gu2*weak_mat_tmp159;
        const s_t weak_mat_tmp305 = weak_mat_tmp138*weak_mat_tmp288 + weak_mat_tmp158*weak_mat_tmp287 - weak_mat_tmp304;
        const s_t weak_mat_tmp306 = gu2*weak_mat_tmp147;
        const s_t weak_mat_tmp307 = weak_mat_tmp163*weak_mat_tmp292 + weak_mat_tmp164*weak_mat_tmp284 - weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*weak_mat_tmp13 - s_t(2)*weak_mat_tmp87);
        const s_t weak_mat_tmp308 = gu2*weak_mat_tmp154;
        const s_t weak_mat_tmp309 = weak_mat_tmp168*weak_mat_tmp276 + weak_mat_tmp308;
        const s_t weak_mat_tmp310 = weak_mat_tmp140*weak_mat_tmp76;
        const s_t weak_mat_tmp311 = weak_mat_tmp175*weak_mat_tmp288 + weak_mat_tmp190*weak_mat_tmp287 + weak_mat_tmp310;
        const s_t weak_mat_tmp312 = gu1*weak_mat_tmp147;
        const s_t weak_mat_tmp313 = weak_mat_tmp194*weak_mat_tmp292 + weak_mat_tmp195*weak_mat_tmp284 + weak_mat_tmp312 + weak_mat_tmp47*(-s_t(2)*weak_mat_tmp12 + s_t(4)*weak_mat_tmp70);
        const s_t weak_mat_tmp314 = gu1*weak_mat_tmp154;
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
        const s_t weak_mat_tmp326 = gu5*weak_mat_tmp23;
        const s_t weak_mat_tmp327 = weak_mat_tmp19*weak_mat_tmp300;
        const s_t weak_mat_tmp328 = weak_mat_tmp137*weak_mat_tmp327 + weak_mat_tmp325*weak_mat_tmp326;
        const s_t weak_mat_tmp329 = s_t(2)*weak_mat_tmp63;
        const s_t weak_mat_tmp330 = weak_mat_tmp180*weak_mat_tmp60;
        const s_t weak_mat_tmp331 = weak_mat_tmp145*weak_mat_tmp322 + weak_mat_tmp146*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp217 - weak_mat_tmp329);
        const s_t weak_mat_tmp332 = weak_mat_tmp168*weak_mat_tmp316;
        const s_t weak_mat_tmp333 = weak_mat_tmp138*weak_mat_tmp325 + weak_mat_tmp158*weak_mat_tmp327;
        const s_t weak_mat_tmp334 = gu6*weak_mat_tmp113;
        const s_t weak_mat_tmp335 = weak_mat_tmp163*weak_mat_tmp322 + weak_mat_tmp164*weak_mat_tmp330 + weak_mat_tmp47*(-weak_mat_tmp296 - weak_mat_tmp334);
        const s_t weak_mat_tmp336 = gu6*weak_mat_tmp23;
        const s_t weak_mat_tmp337 = weak_mat_tmp124*weak_mat_tmp327 + weak_mat_tmp304 + weak_mat_tmp325*weak_mat_tmp336;
        const s_t weak_mat_tmp338 = weak_mat_tmp129*weak_mat_tmp322 + weak_mat_tmp133*weak_mat_tmp330 + weak_mat_tmp306 + weak_mat_tmp47*(s_t(4)*gu6*weak_mat_tmp1 - s_t(2)*weak_mat_tmp13);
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
        const s_t weak_mat_tmp359 = weak_mat_tmp129*weak_mat_tmp350 + weak_mat_tmp133*weak_mat_tmp356 - weak_mat_tmp312 + weak_mat_tmp47*(s_t(4)*gu5*gu6 - s_t(2)*weak_mat_tmp70);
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
        const s_t material0 = trial_grad0*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp22*weak_mat_tmp24 + weak_mat_tmp25*weak_mat_tmp40) + c2*(weak_mat_tmp47*(weak_mat_tmp43 + weak_mat_tmp46) + s_t(2)*weak_mat_tmp48*weak_mat_tmp61 + weak_mat_tmp62*weak_mat_tmp69) + weak_mat_tmp10*pow_2(weak_mat_tmp4) + weak_mat_tmp16*weak_mat_tmp3) + trial_grad1*(c1*(weak_mat_tmp40*weak_mat_tmp74 + weak_mat_tmp79) + c2*(weak_mat_tmp69*weak_mat_tmp80 + weak_mat_tmp86) + weak_mat_tmp16*weak_mat_tmp71 + weak_mat_tmp73) + trial_grad2*(c1*(weak_mat_tmp40*weak_mat_tmp91 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp69*weak_mat_tmp95) + weak_mat_tmp16*weak_mat_tmp90 + weak_mat_tmp89) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp40 + weak_mat_tmp108) + c2*(weak_mat_tmp109*weak_mat_tmp69 + weak_mat_tmp117) + weak_mat_tmp102*weak_mat_tmp16 + weak_mat_tmp104) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp40 + weak_mat_tmp178) + c2*(weak_mat_tmp179*weak_mat_tmp69 + weak_mat_tmp183) + weak_mat_tmp16*weak_mat_tmp184 + weak_mat_tmp187) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp40 + weak_mat_tmp142) + c2*(weak_mat_tmp143*weak_mat_tmp69 + weak_mat_tmp149) + weak_mat_tmp152*weak_mat_tmp16 + weak_mat_tmp156) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp40 + weak_mat_tmp125) + c2*(weak_mat_tmp126*weak_mat_tmp69 + weak_mat_tmp134) + weak_mat_tmp121 + weak_mat_tmp122*weak_mat_tmp16) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp40 + weak_mat_tmp161) + c2*(weak_mat_tmp162*weak_mat_tmp69 + weak_mat_tmp166) + weak_mat_tmp16*weak_mat_tmp169 + weak_mat_tmp171) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp40 + weak_mat_tmp192) + c2*(weak_mat_tmp193*weak_mat_tmp69 + weak_mat_tmp197) + weak_mat_tmp16*weak_mat_tmp198 + weak_mat_tmp201);
        const s_t material1 = trial_grad0*(c1*(weak_mat_tmp205*weak_mat_tmp25 + weak_mat_tmp79) + c2*(weak_mat_tmp210*weak_mat_tmp62 + weak_mat_tmp86) + weak_mat_tmp203*weak_mat_tmp3 + weak_mat_tmp73) + trial_grad1*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp204*weak_mat_tmp76 + weak_mat_tmp205*weak_mat_tmp74) + c2*(s_t(2)*weak_mat_tmp209*weak_mat_tmp83 + weak_mat_tmp210*weak_mat_tmp80 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp43)) + weak_mat_tmp10*pow_2(weak_mat_tmp72) + weak_mat_tmp203*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp205*weak_mat_tmp91 + weak_mat_tmp215) + c2*(weak_mat_tmp210*weak_mat_tmp95 + weak_mat_tmp219) + weak_mat_tmp203*weak_mat_tmp90 + weak_mat_tmp211) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp205 + weak_mat_tmp238) + c2*(weak_mat_tmp109*weak_mat_tmp210 + weak_mat_tmp239) + weak_mat_tmp102*weak_mat_tmp203 + weak_mat_tmp240) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp205 + weak_mat_tmp226) + c2*(weak_mat_tmp179*weak_mat_tmp210 + weak_mat_tmp228) + weak_mat_tmp184*weak_mat_tmp203 + weak_mat_tmp224) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp205 + weak_mat_tmp230) + c2*(weak_mat_tmp143*weak_mat_tmp210 + weak_mat_tmp232) + weak_mat_tmp152*weak_mat_tmp203 + weak_mat_tmp234) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp205 + weak_mat_tmp235) + c2*(weak_mat_tmp126*weak_mat_tmp210 + weak_mat_tmp236) + weak_mat_tmp122*weak_mat_tmp203 + weak_mat_tmp237) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp205 + weak_mat_tmp221) + c2*(weak_mat_tmp162*weak_mat_tmp210 + weak_mat_tmp223) + weak_mat_tmp169*weak_mat_tmp203 + weak_mat_tmp220) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp205 + weak_mat_tmp242) + c2*(weak_mat_tmp193*weak_mat_tmp210 + weak_mat_tmp244) + weak_mat_tmp198*weak_mat_tmp203 + weak_mat_tmp246);
        const s_t material2 = trial_grad0*(c1*(weak_mat_tmp25*weak_mat_tmp250 + weak_mat_tmp94) + c2*(weak_mat_tmp100 + weak_mat_tmp252*weak_mat_tmp62) + weak_mat_tmp248*weak_mat_tmp3 + weak_mat_tmp89) + trial_grad1*(c1*(weak_mat_tmp215 + weak_mat_tmp250*weak_mat_tmp74) + c2*(weak_mat_tmp219 + weak_mat_tmp252*weak_mat_tmp80) + weak_mat_tmp211 + weak_mat_tmp248*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp19 + s_t(4)*weak_mat_tmp214*weak_mat_tmp249 + weak_mat_tmp250*weak_mat_tmp91) + c2*(s_t(2)*weak_mat_tmp251*weak_mat_tmp98 + weak_mat_tmp252*weak_mat_tmp95 + weak_mat_tmp47*(weak_mat_tmp208 + weak_mat_tmp46)) + weak_mat_tmp10*pow_2(weak_mat_tmp88) + weak_mat_tmp248*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp250 + weak_mat_tmp264) + c2*(weak_mat_tmp109*weak_mat_tmp252 + weak_mat_tmp265) + weak_mat_tmp102*weak_mat_tmp248 + weak_mat_tmp266) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp250 + weak_mat_tmp273) + c2*(weak_mat_tmp179*weak_mat_tmp252 + weak_mat_tmp274) + weak_mat_tmp184*weak_mat_tmp248 + weak_mat_tmp275) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp250 + weak_mat_tmp257) + c2*(weak_mat_tmp143*weak_mat_tmp252 + weak_mat_tmp259) + weak_mat_tmp152*weak_mat_tmp248 + weak_mat_tmp253) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp250 + weak_mat_tmp270) + c2*(weak_mat_tmp126*weak_mat_tmp252 + weak_mat_tmp271) + weak_mat_tmp122*weak_mat_tmp248 + weak_mat_tmp272) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp250 + weak_mat_tmp267) + c2*(weak_mat_tmp162*weak_mat_tmp252 + weak_mat_tmp268) + weak_mat_tmp169*weak_mat_tmp248 + weak_mat_tmp269) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp250 + weak_mat_tmp261) + c2*(weak_mat_tmp193*weak_mat_tmp252 + weak_mat_tmp262) + weak_mat_tmp198*weak_mat_tmp248 + weak_mat_tmp260);
        const s_t material3 = trial_grad0*(c1*(weak_mat_tmp108 + weak_mat_tmp25*weak_mat_tmp279) + c2*(weak_mat_tmp117 + weak_mat_tmp285*weak_mat_tmp62) + weak_mat_tmp104 + weak_mat_tmp277*weak_mat_tmp3) + trial_grad1*(c1*(weak_mat_tmp238 + weak_mat_tmp279*weak_mat_tmp74) + c2*(weak_mat_tmp239 + weak_mat_tmp285*weak_mat_tmp80) + weak_mat_tmp240 + weak_mat_tmp277*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp264 + weak_mat_tmp279*weak_mat_tmp91) + c2*(weak_mat_tmp265 + weak_mat_tmp285*weak_mat_tmp95) + weak_mat_tmp266 + weak_mat_tmp277*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp279 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp263*weak_mat_tmp278) + c2*(weak_mat_tmp109*weak_mat_tmp285 + s_t(2)*weak_mat_tmp116*weak_mat_tmp284 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp283)) + weak_mat_tmp10*pow_2(weak_mat_tmp103) + weak_mat_tmp102*weak_mat_tmp277) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp279 + weak_mat_tmp301) + c2*(weak_mat_tmp179*weak_mat_tmp285 + weak_mat_tmp303) + weak_mat_tmp184*weak_mat_tmp277 + weak_mat_tmp299) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp279 + weak_mat_tmp290) + c2*(weak_mat_tmp143*weak_mat_tmp285 + weak_mat_tmp293) + weak_mat_tmp152*weak_mat_tmp277 + weak_mat_tmp286) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp279 + weak_mat_tmp295) + c2*(weak_mat_tmp126*weak_mat_tmp285 + weak_mat_tmp298) + weak_mat_tmp122*weak_mat_tmp277 + weak_mat_tmp294) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp279 + weak_mat_tmp305) + c2*(weak_mat_tmp162*weak_mat_tmp285 + weak_mat_tmp307) + weak_mat_tmp169*weak_mat_tmp277 + weak_mat_tmp309) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp279 + weak_mat_tmp311) + c2*(weak_mat_tmp193*weak_mat_tmp285 + weak_mat_tmp313) + weak_mat_tmp198*weak_mat_tmp277 + weak_mat_tmp315);
        const s_t material4 = trial_grad0*(c1*(weak_mat_tmp178 + weak_mat_tmp25*weak_mat_tmp319) + c2*(weak_mat_tmp183 + weak_mat_tmp323*weak_mat_tmp62) + weak_mat_tmp187 + weak_mat_tmp3*weak_mat_tmp317) + trial_grad1*(c1*(weak_mat_tmp226 + weak_mat_tmp319*weak_mat_tmp74) + c2*(weak_mat_tmp228 + weak_mat_tmp323*weak_mat_tmp80) + weak_mat_tmp224 + weak_mat_tmp317*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp273 + weak_mat_tmp319*weak_mat_tmp91) + c2*(weak_mat_tmp274 + weak_mat_tmp323*weak_mat_tmp95) + weak_mat_tmp275 + weak_mat_tmp317*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp319 + weak_mat_tmp301) + c2*(weak_mat_tmp109*weak_mat_tmp323 + weak_mat_tmp303) + weak_mat_tmp102*weak_mat_tmp317 + weak_mat_tmp299) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp319 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp300*weak_mat_tmp318) + c2*(weak_mat_tmp179*weak_mat_tmp323 + s_t(2)*weak_mat_tmp180*weak_mat_tmp322 + weak_mat_tmp47*(weak_mat_tmp281 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp186) + weak_mat_tmp184*weak_mat_tmp317) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp319 + weak_mat_tmp328) + c2*(weak_mat_tmp143*weak_mat_tmp323 + weak_mat_tmp331) + weak_mat_tmp152*weak_mat_tmp317 + weak_mat_tmp324) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp319 + weak_mat_tmp337) + c2*(weak_mat_tmp126*weak_mat_tmp323 + weak_mat_tmp338) + weak_mat_tmp122*weak_mat_tmp317 + weak_mat_tmp339) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp319 + weak_mat_tmp333) + c2*(weak_mat_tmp162*weak_mat_tmp323 + weak_mat_tmp335) + weak_mat_tmp169*weak_mat_tmp317 + weak_mat_tmp332) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp319 + weak_mat_tmp341) + c2*(weak_mat_tmp193*weak_mat_tmp323 + weak_mat_tmp343) + weak_mat_tmp198*weak_mat_tmp317 + weak_mat_tmp345);
        const s_t material5 = trial_grad0*(c1*(weak_mat_tmp142 + weak_mat_tmp25*weak_mat_tmp349) + c2*(weak_mat_tmp149 + weak_mat_tmp351*weak_mat_tmp62) + weak_mat_tmp156 + weak_mat_tmp3*weak_mat_tmp347) + trial_grad1*(c1*(weak_mat_tmp230 + weak_mat_tmp349*weak_mat_tmp74) + c2*(weak_mat_tmp232 + weak_mat_tmp351*weak_mat_tmp80) + weak_mat_tmp234 + weak_mat_tmp347*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp257 + weak_mat_tmp349*weak_mat_tmp91) + c2*(weak_mat_tmp259 + weak_mat_tmp351*weak_mat_tmp95) + weak_mat_tmp253 + weak_mat_tmp347*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp349 + weak_mat_tmp290) + c2*(weak_mat_tmp109*weak_mat_tmp351 + weak_mat_tmp293) + weak_mat_tmp102*weak_mat_tmp347 + weak_mat_tmp286) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp349 + weak_mat_tmp328) + c2*(weak_mat_tmp179*weak_mat_tmp351 + weak_mat_tmp331) + weak_mat_tmp184*weak_mat_tmp347 + weak_mat_tmp324) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp349 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp326*weak_mat_tmp348) + c2*(weak_mat_tmp143*weak_mat_tmp351 + s_t(2)*weak_mat_tmp145*weak_mat_tmp350 + weak_mat_tmp47*(weak_mat_tmp283 + weak_mat_tmp321)) + weak_mat_tmp10*pow_2(weak_mat_tmp151) + weak_mat_tmp152*weak_mat_tmp347) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp349 + weak_mat_tmp358) + c2*(weak_mat_tmp126*weak_mat_tmp351 + weak_mat_tmp359) + weak_mat_tmp122*weak_mat_tmp347 + weak_mat_tmp360) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp349 + weak_mat_tmp361) + c2*(weak_mat_tmp162*weak_mat_tmp351 + weak_mat_tmp362) + weak_mat_tmp169*weak_mat_tmp347 + weak_mat_tmp363) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp349 + weak_mat_tmp355) + c2*(weak_mat_tmp193*weak_mat_tmp351 + weak_mat_tmp357) + weak_mat_tmp198*weak_mat_tmp347 + weak_mat_tmp352);
        const s_t material6 = trial_grad0*(c1*(weak_mat_tmp125 + weak_mat_tmp25*weak_mat_tmp367) + c2*(weak_mat_tmp134 + weak_mat_tmp371*weak_mat_tmp62) + weak_mat_tmp121 + weak_mat_tmp3*weak_mat_tmp365) + trial_grad1*(c1*(weak_mat_tmp235 + weak_mat_tmp367*weak_mat_tmp74) + c2*(weak_mat_tmp236 + weak_mat_tmp371*weak_mat_tmp80) + weak_mat_tmp237 + weak_mat_tmp365*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp270 + weak_mat_tmp367*weak_mat_tmp91) + c2*(weak_mat_tmp271 + weak_mat_tmp371*weak_mat_tmp95) + weak_mat_tmp272 + weak_mat_tmp365*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp367 + weak_mat_tmp295) + c2*(weak_mat_tmp109*weak_mat_tmp371 + weak_mat_tmp298) + weak_mat_tmp102*weak_mat_tmp365 + weak_mat_tmp294) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp367 + weak_mat_tmp337) + c2*(weak_mat_tmp179*weak_mat_tmp371 + weak_mat_tmp338) + weak_mat_tmp184*weak_mat_tmp365 + weak_mat_tmp339) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp367 + weak_mat_tmp358) + c2*(weak_mat_tmp143*weak_mat_tmp371 + weak_mat_tmp359) + weak_mat_tmp152*weak_mat_tmp365 + weak_mat_tmp360) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp367 + weak_mat_tmp19 + s_t(4)*weak_mat_tmp336*weak_mat_tmp366) + c2*(weak_mat_tmp126*weak_mat_tmp371 + s_t(2)*weak_mat_tmp133*weak_mat_tmp370 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp369)) + weak_mat_tmp10*pow_2(weak_mat_tmp120) + weak_mat_tmp122*weak_mat_tmp365) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp367 + weak_mat_tmp375) + c2*(weak_mat_tmp162*weak_mat_tmp371 + weak_mat_tmp377) + weak_mat_tmp169*weak_mat_tmp365 + weak_mat_tmp372) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp367 + weak_mat_tmp379) + c2*(weak_mat_tmp193*weak_mat_tmp371 + weak_mat_tmp380) + weak_mat_tmp198*weak_mat_tmp365 + weak_mat_tmp378);
        const s_t material7 = trial_grad0*(c1*(weak_mat_tmp161 + weak_mat_tmp25*weak_mat_tmp384) + c2*(weak_mat_tmp166 + weak_mat_tmp387*weak_mat_tmp62) + weak_mat_tmp171 + weak_mat_tmp3*weak_mat_tmp382) + trial_grad1*(c1*(weak_mat_tmp221 + weak_mat_tmp384*weak_mat_tmp74) + c2*(weak_mat_tmp223 + weak_mat_tmp387*weak_mat_tmp80) + weak_mat_tmp220 + weak_mat_tmp382*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp267 + weak_mat_tmp384*weak_mat_tmp91) + c2*(weak_mat_tmp268 + weak_mat_tmp387*weak_mat_tmp95) + weak_mat_tmp269 + weak_mat_tmp382*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp384 + weak_mat_tmp305) + c2*(weak_mat_tmp109*weak_mat_tmp387 + weak_mat_tmp307) + weak_mat_tmp102*weak_mat_tmp382 + weak_mat_tmp309) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp384 + weak_mat_tmp333) + c2*(weak_mat_tmp179*weak_mat_tmp387 + weak_mat_tmp335) + weak_mat_tmp184*weak_mat_tmp382 + weak_mat_tmp332) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp384 + weak_mat_tmp361) + c2*(weak_mat_tmp143*weak_mat_tmp387 + weak_mat_tmp362) + weak_mat_tmp152*weak_mat_tmp382 + weak_mat_tmp363) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp384 + weak_mat_tmp375) + c2*(weak_mat_tmp126*weak_mat_tmp387 + weak_mat_tmp377) + weak_mat_tmp122*weak_mat_tmp382 + weak_mat_tmp372) + trial_grad7*(c1*(s_t(4)*weak_mat_tmp138*weak_mat_tmp383 + weak_mat_tmp157*weak_mat_tmp384 + weak_mat_tmp19) + c2*(weak_mat_tmp162*weak_mat_tmp387 + s_t(2)*weak_mat_tmp164*weak_mat_tmp386 + weak_mat_tmp47*(weak_mat_tmp368 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp168) + weak_mat_tmp169*weak_mat_tmp382) + trial_grad8*(c1*(weak_mat_tmp189*weak_mat_tmp384 + weak_mat_tmp389) + c2*(weak_mat_tmp193*weak_mat_tmp387 + weak_mat_tmp391) + weak_mat_tmp198*weak_mat_tmp382 + weak_mat_tmp388);
        const s_t material8 = trial_grad0*(c1*(weak_mat_tmp192 + weak_mat_tmp25*weak_mat_tmp393) + c2*(weak_mat_tmp197 + weak_mat_tmp394*weak_mat_tmp62) + weak_mat_tmp201 + weak_mat_tmp3*weak_mat_tmp392) + trial_grad1*(c1*(weak_mat_tmp242 + weak_mat_tmp393*weak_mat_tmp74) + c2*(weak_mat_tmp244 + weak_mat_tmp394*weak_mat_tmp80) + weak_mat_tmp246 + weak_mat_tmp392*weak_mat_tmp71) + trial_grad2*(c1*(weak_mat_tmp261 + weak_mat_tmp393*weak_mat_tmp91) + c2*(weak_mat_tmp262 + weak_mat_tmp394*weak_mat_tmp95) + weak_mat_tmp260 + weak_mat_tmp392*weak_mat_tmp90) + trial_grad3*(c1*(weak_mat_tmp106*weak_mat_tmp393 + weak_mat_tmp311) + c2*(weak_mat_tmp109*weak_mat_tmp394 + weak_mat_tmp313) + weak_mat_tmp102*weak_mat_tmp392 + weak_mat_tmp315) + trial_grad4*(c1*(weak_mat_tmp173*weak_mat_tmp393 + weak_mat_tmp341) + c2*(weak_mat_tmp179*weak_mat_tmp394 + weak_mat_tmp343) + weak_mat_tmp184*weak_mat_tmp392 + weak_mat_tmp345) + trial_grad5*(c1*(weak_mat_tmp136*weak_mat_tmp393 + weak_mat_tmp355) + c2*(weak_mat_tmp143*weak_mat_tmp394 + weak_mat_tmp357) + weak_mat_tmp152*weak_mat_tmp392 + weak_mat_tmp352) + trial_grad6*(c1*(weak_mat_tmp123*weak_mat_tmp393 + weak_mat_tmp379) + c2*(weak_mat_tmp126*weak_mat_tmp394 + weak_mat_tmp380) + weak_mat_tmp122*weak_mat_tmp392 + weak_mat_tmp378) + trial_grad7*(c1*(weak_mat_tmp157*weak_mat_tmp393 + weak_mat_tmp389) + c2*(weak_mat_tmp162*weak_mat_tmp394 + weak_mat_tmp391) + weak_mat_tmp169*weak_mat_tmp392 + weak_mat_tmp388) + trial_grad8*(c1*(s_t(4)*weak_mat_tmp176*weak_mat_tmp190 + weak_mat_tmp189*weak_mat_tmp393 + weak_mat_tmp19) + c2*(weak_mat_tmp193*weak_mat_tmp394 + s_t(2)*weak_mat_tmp195*weak_mat_tmp390 + weak_mat_tmp47*(weak_mat_tmp369 + weak_mat_tmp385)) + weak_mat_tmp10*pow_2(weak_mat_tmp200) + weak_mat_tmp198*weak_mat_tmp392);
        const s_t loperand0 = qw * (material0 * adj_lane0 + material1 * adj_lane1 + material2 * adj_lane2);
        const s_t loperand1 = qw * (material0 * adj_lane3 + material1 * adj_lane4 + material2 * adj_lane5);
        const s_t loperand2 = qw * (material0 * adj_lane6 + material1 * adj_lane7 + material2 * adj_lane8);
        const s_t loperand3 = qw * (material3 * adj_lane0 + material4 * adj_lane1 + material5 * adj_lane2);
        const s_t loperand4 = qw * (material3 * adj_lane3 + material4 * adj_lane4 + material5 * adj_lane5);
        const s_t loperand5 = qw * (material3 * adj_lane6 + material4 * adj_lane7 + material5 * adj_lane8);
        const s_t loperand6 = qw * (material6 * adj_lane0 + material7 * adj_lane1 + material8 * adj_lane2);
        const s_t loperand7 = qw * (material6 * adj_lane3 + material7 * adj_lane4 + material8 * adj_lane5);
        const s_t loperand8 = qw * (material6 * adj_lane6 + material7 * adj_lane7 + material8 * adj_lane8);
          bout_data[0][lane] = -(loperand0) - loperand1 - loperand2;
          bout_data[1][lane] = -(loperand3) - loperand4 - loperand5;
          bout_data[2][lane] = -(loperand6) - loperand7 - loperand8;
          bout_data[3][lane] = loperand0;
          bout_data[4][lane] = loperand3;
          bout_data[5][lane] = loperand6;
          bout_data[6][lane] = loperand1;
          bout_data[7][lane] = loperand4;
          bout_data[8][lane] = loperand7;
          bout_data[9][lane] = loperand2;
          bout_data[10][lane] = loperand5;
          bout_data[11][lane] = loperand8;
          }
        }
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

extern "C" int modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa_team(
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
        return modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa(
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
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_tet4_apply_packed_two_pass_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, points, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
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
static SFEM_INLINE int modified_mooney_rivlin_tet4_apply_macro_a_msoa_impl(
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
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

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
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS};
          modified_mooney_rivlin_d3_simplex_tet4_apply_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bh_streams, bout_streams);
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

extern "C" int modified_mooney_rivlin_tet4_apply_macro_a_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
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
        return sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_apply_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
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
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_tet4_apply_macro_a_msoa_team(scalar_bytes, level, nelements, 0, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

extern "C" int modified_mooney_rivlin_tet4_apply_a_msoa_team(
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
        return sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, element_begin, element_end, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, element_begin, element_end, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_apply_a_msoa(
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
      return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = modified_mooney_rivlin_tet4_apply_a_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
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
static SFEM_INLINE int modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_impl(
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
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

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
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS};
          modified_mooney_rivlin_d3_simplex_tet4_hessian_diag_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bout_streams);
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

extern "C" int modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)out0, (double *)out1, (double *)out2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)out0, (float *)out1, (float *)out2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_hessian_diag_a_msoa(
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
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 3, (double *)values + 0, (double *)values + 1, (double *)values + 2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 3, (float *)values + 0, (float *)values + 1, (float *)values + 2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_impl(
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
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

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
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[0] * NO + 3) * VS, pk_out + (at[0] * NO + 4) * VS, pk_out + (at[0] * NO + 5) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[1] * NO + 3) * VS, pk_out + (at[1] * NO + 4) * VS, pk_out + (at[1] * NO + 5) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[2] * NO + 3) * VS, pk_out + (at[2] * NO + 4) * VS, pk_out + (at[2] * NO + 5) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS, pk_out + (at[3] * NO + 3) * VS, pk_out + (at[3] * NO + 4) * VS, pk_out + (at[3] * NO + 5) * VS};
          modified_mooney_rivlin_d3_simplex_tet4_hessian_block_diag_sym_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bout_streams);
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

extern "C" int modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t c1,
    const real_t c2,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const void *const RSTR uy,
    const void *const RSTR uz,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    void *const RSTR out3,
    void *const RSTR out4,
    void *const RSTR out5,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)out0, (double *)out1, (double *)out2, (double *)out3, (double *)out4, (double *)out5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)out0, (float *)out1, (float *)out2, (float *)out3, (float *)out4, (float *)out5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_hessian_block_diag_sym_a_msoa(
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
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 6, (double *)values + 0, (double *)values + 1, (double *)values + 2, (double *)values + 3, (double *)values + 4, (double *)values + 5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 6, (float *)values + 0, (float *)values + 1, (float *)values + 2, (float *)values + 3, (float *)values + 4, (float *)values + 5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static SFEM_INLINE void modified_mooney_rivlin_tet4_hessian_a_msoa_find_cols(
    const idx_t *const RSTR targets,
    const idx_t *const RSTR row,
    const int lenrow,
    idx_t *const RSTR ks) {
#pragma unroll(4)
  for (int d = 0; d < 4; ++d) {
    ks[d] = 0;
  }
  for (int k = 0; k < lenrow; ++k) {
#pragma unroll(4)
    for (int d = 0; d < 4; ++d) {
      ks[d] += row[k] < targets[d];
    }
  }
}

template <typename s_t, typename v_t, typename Owned>
static SFEM_INLINE void modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    const Owned &owned,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  count_t entries[NS * NS];
  idx_t ks[NS];
  bool has_row[NS];
  for (int i = 0; i < NS; ++i) {
    const idx_t dof_i = ev[i];
    const count_t row_begin = rowptr[dof_i];
    const int lenrow = (int)(rowptr[dof_i + 1] - row_begin);
    const idx_t *const RSTR cols = &colidx[row_begin];
    has_row[i] = lenrow > 0 && owned(dof_i);
    modified_mooney_rivlin_tet4_hessian_a_msoa_find_cols(ev, cols, lenrow, ks);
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
static SFEM_INLINE void modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_block_diag_sym(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    s_t *const RSTR values) {
  static constexpr int NC = 3;
  static constexpr int NS = 4;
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
static int modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl(
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR elements,
    const g_t *const RSTR g_adj0,
    const g_t *const RSTR g_adj1,
    const g_t *const RSTR g_adj2,
    const g_t *const RSTR g_adj3,
    const g_t *const RSTR g_adj4,
    const g_t *const RSTR g_adj5,
    const g_t *const RSTR g_adj6,
    const g_t *const RSTR g_adj7,
    const g_t *const RSTR g_adj8,
    const g_t *const RSTR g_det0,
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
  static constexpr int NQ = 1;
  static constexpr int NS = 4;
  static constexpr int NDOFS = NC * NS;
  const s_t *const u_components[NC] = {ux, uy, uz};

  static_assert(FORMAT == 1 || FORMAT == 6,
                "this kernel has no scatter for the requested matrix format");
  auto assemble_element = [&](const ptrdiff_t element, [[maybe_unused]] const auto &owned) {
    idx_t ev[NS];
    s_t element_matrix[NDOFS * NDOFS];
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
        bu_data[shape * NC + d] = u_components[d][node * u_stride];
      }
    }


    badj0[0] = s_t(g_adj0[element]);
    badj1[0] = s_t(g_adj1[element]);
    badj2[0] = s_t(g_adj2[element]);
    badj3[0] = s_t(g_adj3[element]);
    badj4[0] = s_t(g_adj4[element]);
    badj5[0] = s_t(g_adj5[element]);
    badj6[0] = s_t(g_adj6[element]);
    badj7[0] = s_t(g_adj7[element]);
    badj8[0] = s_t(g_adj8[element]);
    bdet0[0] = s_t(g_det0[element]);

    if constexpr (PROJECT) {
      const s_t projected_grad_ref_x[NS] = {s_t(-1), s_t(1), s_t(0), s_t(0)};
      const s_t projected_grad_ref_y[NS] = {s_t(-1), s_t(0), s_t(1), s_t(0)};
      const s_t projected_grad_ref_z[NS] = {s_t(-1), s_t(0), s_t(0), s_t(1)};
      const s_t projected_q_weight[1] = {s_t(1) / s_t(6)};
      modified_mooney_rivlin_d3_simplex_direct_hessian_reference_element_matrix<s_t, NQ, NS, PROJECT>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, projected_grad_ref_x, projected_grad_ref_y, projected_grad_ref_z, projected_q_weight, c1, c2, kappa, bu_data, element_matrix);
    } else {
      modified_mooney_rivlin_d3_simplex_tet4_direct_hessian_element_matrix<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_data, element_matrix);
    }

    if constexpr (FORMAT == 1) {
      modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_bsr(ev, element_matrix, owned, rowptr, colidx, values);
    } else if constexpr (FORMAT == 6) {
      modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_block_diag_sym(ev, element_matrix, values);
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

extern "C" int modified_mooney_rivlin_tet4_hessian_bsr_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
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
            return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 1>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, float, geom_t, 1>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 1>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("modified_mooney_rivlin_tet4_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_hessian_bsr_psd_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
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
            return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 1, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, float, geom_t, 1, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 1, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("modified_mooney_rivlin_tet4_hessian_bsr_psd_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int modified_mooney_rivlin_tet4_hessian_block_diag_sym_psd_a_msoa(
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
        void *const RSTR values
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 6, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, nullptr, nullptr, (double *)values, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }
    case (int)sizeof(float): {
        return sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 6, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, nullptr, nullptr, (float *)values, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_block_diag_sym_psd_a_msoa", -1, (int)scalar_bytes);
}
