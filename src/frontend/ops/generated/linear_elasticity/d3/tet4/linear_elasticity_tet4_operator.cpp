#include <cstdio>
#include <type_traits>
#include "linear_elasticity_d3_simplex_local.hpp"
#include "linear_elasticity_d3_simplex_hessian.hpp"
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

static const KernelDiagnostics linear_elasticity_tet4_objective_soa_diagnostics_data = {
  "linear_elasticity_tet4_objective_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  2,
  12,
  0,
  0,
  0,
  1,
  1,
  {134, 183, 1, 0, 0, 0, 0, 0},
  {134, 183, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *linear_elasticity_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_objective_steps_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t lmbda,
    const s_t mu,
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
          linear_elasticity_d3_simplex_tet4_affine_objective_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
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

extern "C" int linear_elasticity_tet4_objective_steps_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        return sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_objective_steps_a_msoa(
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
        const real_t lmbda,
        const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, lmbda, mu, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, lmbda, mu, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_objective_steps_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics linear_elasticity_tet4_gradient_soa_diagnostics_data = {
  "linear_elasticity_tet4_gradient_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  2,
  12,
  0,
  0,
  0,
  12,
  12,
  {83, 69, 1, 0, 0, 0, 0, 0},
  {83, 69, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *linear_elasticity_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet4_gradient_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_gradient_packed_i_msoa_impl(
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
    const s_t lmbda,
    const s_t mu,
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
        const s_t weak_mat_tmp0 = s_t(2)*gu0;
        const s_t weak_mat_tmp1 = s_t(2)*gu4;
        const s_t weak_mat_tmp2 = s_t(2)*gu8;
        const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
        const s_t weak_mat_tmp4 = mu*(gu1 + gu3);
        const s_t weak_mat_tmp5 = mu*(gu2 + gu6);
        const s_t weak_mat_tmp6 = mu*(gu5 + gu7);
        const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
        const s_t material1 = weak_mat_tmp4;
        const s_t material2 = weak_mat_tmp5;
        const s_t material3 = weak_mat_tmp4;
        const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
        const s_t material5 = weak_mat_tmp6;
        const s_t material6 = weak_mat_tmp5;
        const s_t material7 = weak_mat_tmp6;
        const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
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

extern "C" int linear_elasticity_tet4_gradient_packed_i_msoa(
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
    const real_t lmbda,
    const real_t mu,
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
        return linear_elasticity_tet4_gradient_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, lmbda, mu, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return linear_elasticity_tet4_gradient_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, lmbda, mu, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_gradient_packed_i_msoa", -1, (int)scalar_bytes);
}

template <typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_gradient_packed_two_pass_i_msoa_impl(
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
    const s_t lmbda,
    const s_t mu,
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
        const s_t weak_mat_tmp0 = s_t(2)*gu0;
        const s_t weak_mat_tmp1 = s_t(2)*gu4;
        const s_t weak_mat_tmp2 = s_t(2)*gu8;
        const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
        const s_t weak_mat_tmp4 = mu*(gu1 + gu3);
        const s_t weak_mat_tmp5 = mu*(gu2 + gu6);
        const s_t weak_mat_tmp6 = mu*(gu5 + gu7);
        const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
        const s_t material1 = weak_mat_tmp4;
        const s_t material2 = weak_mat_tmp5;
        const s_t material3 = weak_mat_tmp4;
        const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
        const s_t material5 = weak_mat_tmp6;
        const s_t material6 = weak_mat_tmp5;
        const s_t material7 = weak_mat_tmp6;
        const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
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

extern "C" int linear_elasticity_tet4_gradient_packed_two_pass_i_msoa(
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
    const real_t lmbda,
    const real_t mu,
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
        return linear_elasticity_tet4_gradient_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, lmbda, mu, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return linear_elasticity_tet4_gradient_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, lmbda, mu, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_gradient_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_gradient_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t lmbda,
    const s_t mu,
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
          linear_elasticity_d3_simplex_tet4_affine_gradient_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bu_streams, bout_streams);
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

extern "C" int linear_elasticity_tet4_gradient_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_gradient_a_msoa(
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
        const real_t lmbda,
        const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, lmbda, mu, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, lmbda, mu, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics linear_elasticity_tet4_apply_soa_diagnostics_data = {
  "linear_elasticity_tet4_apply_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  2,
  0,
  12,
  0,
  0,
  12,
  12,
  {83, 69, 1, 0, 0, 0, 0, 0},
  {83, 69, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *linear_elasticity_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet4_apply_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_apply_packed_i_msoa_impl(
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
    const s_t lmbda,
    const s_t mu,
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
      const s_t *const h_components[NC] = {hx, hy, hz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;
        const s_t *const RSTR h_component = h_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_h_component[k] = h_component[node * h_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_h_component[n_contiguous + k] = h_component[node * h_stride];
        }
      }

      const geom_t *const RSTR pack_x = pk_coordinates + 0 * max_nodes_per_pack;
      const geom_t *const RSTR pack_y = pk_coordinates + 1 * max_nodes_per_pack;
      const geom_t *const RSTR pack_z = pk_coordinates + 2 * max_nodes_per_pack;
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
          const s_t grad_h_ref0 = -(pack_h0[node0]) + pack_h0[node1];
          const s_t grad_h_ref1 = -(pack_h0[node0]) + pack_h0[node2];
          const s_t grad_h_ref2 = -(pack_h0[node0]) + pack_h0[node3];
          const s_t grad_h_ref3 = -(pack_h1[node0]) + pack_h1[node1];
          const s_t grad_h_ref4 = -(pack_h1[node0]) + pack_h1[node2];
          const s_t grad_h_ref5 = -(pack_h1[node0]) + pack_h1[node3];
          const s_t grad_h_ref6 = -(pack_h2[node0]) + pack_h2[node1];
          const s_t grad_h_ref7 = -(pack_h2[node0]) + pack_h2[node2];
          const s_t grad_h_ref8 = -(pack_h2[node0]) + pack_h2[node3];
          const s_t idet = s_t(1) / det_lane0;
          const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
          const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
          const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
          const s_t trial_grad3 = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
          const s_t trial_grad4 = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
          const s_t trial_grad5 = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
          const s_t trial_grad6 = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
          const s_t trial_grad7 = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
          const s_t trial_grad8 = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
        const s_t weak_mat_tmp0 = s_t(2)*trial_grad0;
        const s_t weak_mat_tmp1 = s_t(2)*trial_grad4;
        const s_t weak_mat_tmp2 = s_t(2)*trial_grad8;
        const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
        const s_t weak_mat_tmp4 = mu*(trial_grad1 + trial_grad3);
        const s_t weak_mat_tmp5 = mu*(trial_grad2 + trial_grad6);
        const s_t weak_mat_tmp6 = mu*(trial_grad5 + trial_grad7);
        const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
        const s_t material1 = weak_mat_tmp4;
        const s_t material2 = weak_mat_tmp5;
        const s_t material3 = weak_mat_tmp4;
        const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
        const s_t material5 = weak_mat_tmp6;
        const s_t material6 = weak_mat_tmp5;
        const s_t material7 = weak_mat_tmp6;
        const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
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

extern "C" int linear_elasticity_tet4_apply_packed_i_msoa_team(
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
    const real_t lmbda,
    const real_t mu,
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
        return linear_elasticity_tet4_apply_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, lmbda, mu, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return linear_elasticity_tet4_apply_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, lmbda, mu, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_packed_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_apply_packed_i_msoa(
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
    const real_t lmbda,
    const real_t mu,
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
      return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_packed_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = linear_elasticity_tet4_apply_packed_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

template <typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_apply_packed_two_pass_i_msoa_impl(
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
    const s_t lmbda,
    const s_t mu,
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
      const s_t *const h_components[NC] = {hx, hy, hz};
      s_t *const out_components[NC] = {outx, outy, outz};
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR pk_component_out = pk_out + d * max_nodes_per_pack;
        s_t *const RSTR pk_h_component = pk_h + d * max_nodes_per_pack;
        const s_t *const RSTR h_component = h_components[d];
        for (ptrdiff_t k = 0; k < n_pack_nodes; ++k) {
          pk_component_out[k] = s_t(0);
        }
        for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
          const idx_t node = owned_nodes_ptr[pack] + k;
          pk_h_component[k] = h_component[node * h_stride];
        }
        for (ptrdiff_t k = 0; k < n_ghost; ++k) {
          const idx_t node = ghosts[k];
          pk_h_component[n_contiguous + k] = h_component[node * h_stride];
        }
      }

      const geom_t *const RSTR pack_x = pk_coordinates + 0 * max_nodes_per_pack;
      const geom_t *const RSTR pack_y = pk_coordinates + 1 * max_nodes_per_pack;
      const geom_t *const RSTR pack_z = pk_coordinates + 2 * max_nodes_per_pack;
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
          const s_t grad_h_ref0 = -(pack_h0[node0]) + pack_h0[node1];
          const s_t grad_h_ref1 = -(pack_h0[node0]) + pack_h0[node2];
          const s_t grad_h_ref2 = -(pack_h0[node0]) + pack_h0[node3];
          const s_t grad_h_ref3 = -(pack_h1[node0]) + pack_h1[node1];
          const s_t grad_h_ref4 = -(pack_h1[node0]) + pack_h1[node2];
          const s_t grad_h_ref5 = -(pack_h1[node0]) + pack_h1[node3];
          const s_t grad_h_ref6 = -(pack_h2[node0]) + pack_h2[node1];
          const s_t grad_h_ref7 = -(pack_h2[node0]) + pack_h2[node2];
          const s_t grad_h_ref8 = -(pack_h2[node0]) + pack_h2[node3];
          const s_t idet = s_t(1) / det_lane0;
          const s_t trial_grad0 = (grad_h_ref0 * adj_lane0 + grad_h_ref1 * adj_lane3 + grad_h_ref2 * adj_lane6) * idet;
          const s_t trial_grad1 = (grad_h_ref0 * adj_lane1 + grad_h_ref1 * adj_lane4 + grad_h_ref2 * adj_lane7) * idet;
          const s_t trial_grad2 = (grad_h_ref0 * adj_lane2 + grad_h_ref1 * adj_lane5 + grad_h_ref2 * adj_lane8) * idet;
          const s_t trial_grad3 = (grad_h_ref3 * adj_lane0 + grad_h_ref4 * adj_lane3 + grad_h_ref5 * adj_lane6) * idet;
          const s_t trial_grad4 = (grad_h_ref3 * adj_lane1 + grad_h_ref4 * adj_lane4 + grad_h_ref5 * adj_lane7) * idet;
          const s_t trial_grad5 = (grad_h_ref3 * adj_lane2 + grad_h_ref4 * adj_lane5 + grad_h_ref5 * adj_lane8) * idet;
          const s_t trial_grad6 = (grad_h_ref6 * adj_lane0 + grad_h_ref7 * adj_lane3 + grad_h_ref8 * adj_lane6) * idet;
          const s_t trial_grad7 = (grad_h_ref6 * adj_lane1 + grad_h_ref7 * adj_lane4 + grad_h_ref8 * adj_lane7) * idet;
          const s_t trial_grad8 = (grad_h_ref6 * adj_lane2 + grad_h_ref7 * adj_lane5 + grad_h_ref8 * adj_lane8) * idet;
        const s_t weak_mat_tmp0 = s_t(2)*trial_grad0;
        const s_t weak_mat_tmp1 = s_t(2)*trial_grad4;
        const s_t weak_mat_tmp2 = s_t(2)*trial_grad8;
        const s_t weak_mat_tmp3 = ((s_t(1) / s_t(2)))*lmbda*(weak_mat_tmp0 + weak_mat_tmp1 + weak_mat_tmp2);
        const s_t weak_mat_tmp4 = mu*(trial_grad1 + trial_grad3);
        const s_t weak_mat_tmp5 = mu*(trial_grad2 + trial_grad6);
        const s_t weak_mat_tmp6 = mu*(trial_grad5 + trial_grad7);
        const s_t material0 = mu*weak_mat_tmp0 + weak_mat_tmp3;
        const s_t material1 = weak_mat_tmp4;
        const s_t material2 = weak_mat_tmp5;
        const s_t material3 = weak_mat_tmp4;
        const s_t material4 = mu*weak_mat_tmp1 + weak_mat_tmp3;
        const s_t material5 = weak_mat_tmp6;
        const s_t material6 = weak_mat_tmp5;
        const s_t material7 = weak_mat_tmp6;
        const s_t material8 = mu*weak_mat_tmp2 + weak_mat_tmp3;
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

extern "C" int linear_elasticity_tet4_apply_packed_two_pass_i_msoa_team(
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
    const real_t lmbda,
    const real_t mu,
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
        return linear_elasticity_tet4_apply_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, lmbda, mu, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return linear_elasticity_tet4_apply_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, lmbda, mu, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_apply_packed_two_pass_i_msoa(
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
    const real_t lmbda,
    const real_t mu,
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
      return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = linear_elasticity_tet4_apply_packed_two_pass_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, points, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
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
static SFEM_INLINE int linear_elasticity_tet4_apply_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t lmbda,
    const s_t mu,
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
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS};
          linear_elasticity_d3_simplex_tet4_affine_apply_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bh_streams, bout_streams);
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

extern "C" int linear_elasticity_tet4_apply_macro_a_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, element_begin, element_end, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_apply_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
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
      return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = linear_elasticity_tet4_apply_macro_a_msoa_team(scalar_bytes, level, nelements, 0, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

extern "C" int linear_elasticity_tet4_apply_a_msoa_team(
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
        const real_t lmbda,
        const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, element_begin, element_end, nnodes, elements, geometry, lmbda, mu, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, element_begin, element_end, nnodes, elements, geometry, lmbda, mu, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_apply_a_msoa(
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
        const real_t lmbda,
        const real_t mu,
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
      return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = linear_elasticity_tet4_apply_a_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, lmbda, mu, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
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
static SFEM_INLINE int linear_elasticity_tet4_hessian_diag_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t lmbda,
    const s_t mu,
    const ptrdiff_t out_stride,
    s_t *const RSTR out0,
    s_t *const RSTR out1,
    s_t *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NO = 3;
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

#pragma omp parallel
  {
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0, out1, out2};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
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
        s_t of_element[NS * NO * VS] = {};
        const int ne = VS;
        s_t *bout_streams[NS * NO] = {of_element + (0 * NO + 0) * VS, of_element + (0 * NO + 1) * VS, of_element + (0 * NO + 2) * VS, of_element + (1 * NO + 0) * VS, of_element + (1 * NO + 1) * VS, of_element + (1 * NO + 2) * VS, of_element + (2 * NO + 0) * VS, of_element + (2 * NO + 1) * VS, of_element + (2 * NO + 2) * VS, of_element + (3 * NO + 0) * VS, of_element + (3 * NO + 1) * VS, of_element + (3 * NO + 2) * VS};
        linear_elasticity_d3_simplex_tet4_affine_hessian_diag_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bout_streams);
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          for (int i = 0; i < NS; ++i) {
            for (int d = 0; d < NO; ++d) {
              const s_t *const RSTR from = of_element + (i * NO + d) * VS;
              s_t *const RSTR to = pk_out + (at[i] * NO + d) * VS;
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] += from[lane];
              }
            }
          }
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

extern "C" int linear_elasticity_tet4_hessian_diag_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const RSTR out1,
    void *const RSTR out2,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, (double *)out0, (double *)out1, (double *)out2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, (float *)out0, (float *)out1, (float *)out2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_diag_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_hessian_diag_a_msoa(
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
        const real_t lmbda,
        const real_t mu,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, lmbda, mu, 3, (double *)values + 0, (double *)values + 1, (double *)values + 2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, lmbda, mu, 3, (float *)values + 0, (float *)values + 1, (float *)values + 2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t lmbda,
    const s_t mu,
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
  static constexpr int NO = 6;
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

#pragma omp parallel
  {
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0, out1, out2, out3, out4, out5};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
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
        s_t of_element[NS * NO * VS] = {};
        const int ne = VS;
        s_t *bout_streams[NS * NO] = {of_element + (0 * NO + 0) * VS, of_element + (0 * NO + 1) * VS, of_element + (0 * NO + 2) * VS, of_element + (0 * NO + 3) * VS, of_element + (0 * NO + 4) * VS, of_element + (0 * NO + 5) * VS, of_element + (1 * NO + 0) * VS, of_element + (1 * NO + 1) * VS, of_element + (1 * NO + 2) * VS, of_element + (1 * NO + 3) * VS, of_element + (1 * NO + 4) * VS, of_element + (1 * NO + 5) * VS, of_element + (2 * NO + 0) * VS, of_element + (2 * NO + 1) * VS, of_element + (2 * NO + 2) * VS, of_element + (2 * NO + 3) * VS, of_element + (2 * NO + 4) * VS, of_element + (2 * NO + 5) * VS, of_element + (3 * NO + 0) * VS, of_element + (3 * NO + 1) * VS, of_element + (3 * NO + 2) * VS, of_element + (3 * NO + 3) * VS, of_element + (3 * NO + 4) * VS, of_element + (3 * NO + 5) * VS};
        linear_elasticity_d3_simplex_tet4_affine_hessian_block_diag_sym_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bout_streams);
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          for (int i = 0; i < NS; ++i) {
            for (int d = 0; d < NO; ++d) {
              const s_t *const RSTR from = of_element + (i * NO + d) * VS;
              s_t *const RSTR to = pk_out + (at[i] * NO + d) * VS;
              #pragma omp simd
              for (int lane = 0; lane < VS; ++lane) {
                to[lane] += from[lane];
              }
            }
          }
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

extern "C" int linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const real_t lmbda,
    const real_t mu,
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
        return sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, (double *)out0, (double *)out1, (double *)out2, (double *)out3, (double *)out4, (double *)out5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, out_stride, (float *)out0, (float *)out1, (float *)out2, (float *)out3, (float *)out4, (float *)out5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int linear_elasticity_tet4_hessian_block_diag_sym_a_msoa(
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
        const real_t lmbda,
        const real_t mu,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, lmbda, mu, 6, (double *)values + 0, (double *)values + 1, (double *)values + 2, (double *)values + 3, (double *)values + 4, (double *)values + 5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, lmbda, mu, 6, (float *)values + 0, (float *)values + 1, (float *)values + 2, (float *)values + 3, (float *)values + 4, (float *)values + 5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, typename v_t>
static int linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t,
    const ptrdiff_t nnodes,
    idx_t **const RSTR elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t lmbda,
    const s_t mu,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values,
    const count_t *const RSTR n2e_ptr,
    const element_idx_t *const RSTR n2e_idx) {
  return assemble_affine_bsr<Lattice, 3, 10, s_t, v_t>(
      level, nnodes, elements, g_jacs, rowptr, colidx, values, n2e_ptr, n2e_idx,
      [&](const s_t (&g)[10][1], s_t *const RSTR element_matrix) {
        linear_elasticity_d3_simplex_tet4_affine_element_matrix<s_t, Lattice::NS>(g[0][0], g[1][0], g[2][0], g[3][0], g[4][0], g[5][0], g[6][0], g[7][0], g[8][0], g[9][0], lmbda, mu, element_matrix);
      });
}

}  // namespace codegen
}  // namespace sfem

extern "C" int linear_elasticity_tet4_hessian_bsr_macro_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_jacs,
        const real_t lmbda,
        const real_t mu,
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
            return sfem::codegen::linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double, double>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx);
        }
        case (int)sizeof(float): {
            return sfem::codegen::linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double, float>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float, float>(level, nelements, nnodes, macro_elements, g_jacs, lmbda, mu, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("linear_elasticity_tet4_hessian_bsr_macro_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int linear_elasticity_tet4_hessian_bsr_a_msoa(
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
        const real_t lmbda,
        const real_t mu,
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
            const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
            return sfem::codegen::linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double, double>(1, nelements, nnodes, elements, geometry, lmbda, mu, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx);
        }
        case (int)sizeof(float): {
            const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
            return sfem::codegen::linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double, float>(1, nelements, nnodes, elements, geometry, lmbda, mu, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
            return sfem::codegen::linear_elasticity_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float, float>(1, nelements, nnodes, elements, geometry, lmbda, mu, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("linear_elasticity_tet4_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}
