#include <cstdio>
#include <type_traits>
#include "mooney_rivlin_prony_d3_simplex_local.hpp"
#include "mooney_rivlin_prony_d3_simplex_hessian.hpp"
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

static const KernelDiagnostics mooney_rivlin_prony_tet4_objective_soa_diagnostics_data = {
  "mooney_rivlin_prony_tet4_objective_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  4,
  12,
  0,
  6,
  6,
  1,
  1,
  {123, 159, 2, 0, 1, 0, 0, 0},
  {123, 159, 2, 0, 1, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *mooney_rivlin_prony_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::mooney_rivlin_prony_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_objective_steps_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
          const int ne = n_filled;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS};
          mooney_rivlin_prony_d3_simplex_tet4_objective_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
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

extern "C" int mooney_rivlin_prony_tet4_objective_steps_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
        return sfem::codegen::mooney_rivlin_prony_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::mooney_rivlin_prony_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_objective_steps_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics mooney_rivlin_prony_tet4_gradient_soa_diagnostics_data = {
  "mooney_rivlin_prony_tet4_gradient_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  4,
  12,
  0,
  6,
  6,
  12,
  12,
  {200, 226, 2, 0, 1, 0, 0, 0},
  {200, 226, 2, 0, 1, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *mooney_rivlin_prony_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::mooney_rivlin_prony_tet4_gradient_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_gradient_packed_i_msoa_impl(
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
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
        const ptrdiff_t qp_stride = nelements;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          const s_t *const RSTR iso_history_q = iso_history + evb;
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
          const s_t iso_history_qp[6] = {iso_history_q[lane], iso_history_q[1 * qp_stride + lane], iso_history_q[2 * qp_stride + lane], iso_history_q[3 * qp_stride + lane], iso_history_q[4 * qp_stride + lane], iso_history_q[5 * qp_stride + lane]};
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
        const s_t weak_mat_tmp0 = gu0 + s_t(1);
        const s_t weak_mat_tmp1 = -gu8;
        const s_t weak_mat_tmp2 = gu5*gu7;
        const s_t weak_mat_tmp3 = gu8 + s_t(1);
        const s_t weak_mat_tmp4 = gu4 + s_t(1);
        const s_t weak_mat_tmp5 = gu1*gu5 - gu2*weak_mat_tmp4;
        const s_t weak_mat_tmp6 = gu2*gu3 - gu5*weak_mat_tmp0;
        const s_t weak_mat_tmp7 = gu1*gu3;
        const s_t weak_mat_tmp8 = weak_mat_tmp0*weak_mat_tmp4 - weak_mat_tmp7;
        const s_t weak_mat_tmp9 = gu6*weak_mat_tmp5 + gu7*weak_mat_tmp6 + weak_mat_tmp3*weak_mat_tmp8;
        const s_t weak_mat_tmp10 = sfem_rcbrt(weak_mat_tmp9);
        const s_t weak_mat_tmp11 = C10*pow_2(weak_mat_tmp10);
        const s_t weak_mat_tmp12 = pow_m1(weak_mat_tmp9);
        const s_t weak_mat_tmp13 = C01*weak_mat_tmp10*weak_mat_tmp12;
        const s_t weak_mat_tmp14 = s_t(2)*weak_mat_tmp11 + s_t(4)*weak_mat_tmp13;
        const s_t weak_mat_tmp15 = iso_relaxation_gamma*weak_mat_tmp14;
        const s_t weak_mat_tmp16 = pow_2(gu1) + gu4*(gu4 + s_t(2)) + pow_2(gu7);
        const s_t weak_mat_tmp17 = pow_2(gu2) + pow_2(gu5) + gu8*(gu8 + s_t(2));
        const s_t weak_mat_tmp18 = weak_mat_tmp16 + weak_mat_tmp17;
        const s_t weak_mat_tmp19 = gu1*weak_mat_tmp0 + gu3*weak_mat_tmp4 + gu6*gu7;
        const s_t weak_mat_tmp20 = gu2*weak_mat_tmp0 + gu3*gu5 + gu6*weak_mat_tmp3;
        const s_t weak_mat_tmp21 = iso_relaxation_gamma*weak_mat_tmp12;
        const s_t weak_mat_tmp22 = s_t(2)*C01*weak_mat_tmp10*weak_mat_tmp21;
        const s_t weak_mat_tmp23 = -weak_mat_tmp2 + weak_mat_tmp3*weak_mat_tmp4;
        const s_t weak_mat_tmp24 = -weak_mat_tmp5;
        const s_t weak_mat_tmp25 = gu6*weak_mat_tmp24;
        const s_t weak_mat_tmp26 = -weak_mat_tmp6;
        const s_t weak_mat_tmp27 = gu0*weak_mat_tmp4 + gu4;
        const s_t weak_mat_tmp28 = gu0*(gu0 + s_t(2)) + pow_2(gu3) + pow_2(gu6);
        const s_t weak_mat_tmp29 = weak_mat_tmp18 + weak_mat_tmp28;
        const s_t weak_mat_tmp30 = gu1*weak_mat_tmp3 - gu2*gu7;
        const s_t weak_mat_tmp31 = gu1*gu2 + gu5*weak_mat_tmp4 + gu7*weak_mat_tmp3;
        const s_t weak_mat_tmp32 = K*(gu7*weak_mat_tmp26 + gu8*(weak_mat_tmp7 + s_t(-1)) + weak_mat_tmp25 - weak_mat_tmp27*weak_mat_tmp3 + weak_mat_tmp7) - weak_mat_tmp21*(-(s_t(2) / s_t(3))*weak_mat_tmp11*weak_mat_tmp29 - (s_t(4) / s_t(3))*weak_mat_tmp13*(weak_mat_tmp16*weak_mat_tmp17 + weak_mat_tmp18*weak_mat_tmp28 - pow_2(weak_mat_tmp19) - pow_2(weak_mat_tmp20) + s_t(2)*weak_mat_tmp29 - pow_2(weak_mat_tmp31)) - weak_mat_tmp14*(-gu0*weak_mat_tmp23 + gu3*weak_mat_tmp30 - gu4*weak_mat_tmp3 - gu8 + weak_mat_tmp2 + weak_mat_tmp25));
        const s_t weak_mat_tmp33 = -weak_mat_tmp32;
        const s_t weak_mat_tmp34 = weak_mat_tmp17 + weak_mat_tmp28;
        const s_t weak_mat_tmp35 = weak_mat_tmp15 + weak_mat_tmp32;
        const s_t weak_mat_tmp36 = weak_mat_tmp16 + weak_mat_tmp28;
        const s_t weak_mat_tmp37 = gu2*gu6;
        const s_t material0 = gu1*iso_history_qp[3] + gu2*iso_history_qp[4] + iso_history_qp[0]*weak_mat_tmp0 - weak_mat_tmp15*(-gu0 + gu4*weak_mat_tmp3 - weak_mat_tmp1 - weak_mat_tmp2) + weak_mat_tmp22*(-gu1*weak_mat_tmp19 - gu2*weak_mat_tmp20 + weak_mat_tmp0*weak_mat_tmp18) + weak_mat_tmp23*weak_mat_tmp33;
        const s_t material1 = gu1*iso_history_qp[1] + gu1*weak_mat_tmp15 + gu2*iso_history_qp[5] + iso_history_qp[3]*weak_mat_tmp0 + weak_mat_tmp22*(gu1*weak_mat_tmp34 - gu2*weak_mat_tmp31 - weak_mat_tmp0*weak_mat_tmp19) + weak_mat_tmp35*(gu3*weak_mat_tmp3 - gu5*gu6);
        const s_t material2 = gu1*iso_history_qp[5] + gu2*iso_history_qp[2] + gu2*weak_mat_tmp15 + iso_history_qp[4]*weak_mat_tmp0 + weak_mat_tmp22*(-gu1*weak_mat_tmp31 + gu2*weak_mat_tmp36 - weak_mat_tmp0*weak_mat_tmp20) + weak_mat_tmp35*(-gu3*gu7 + gu6*weak_mat_tmp4);
        const s_t material3 = gu3*iso_history_qp[0] + gu3*weak_mat_tmp15 + gu5*iso_history_qp[4] + iso_history_qp[3]*weak_mat_tmp4 + weak_mat_tmp22*(gu3*weak_mat_tmp18 - gu5*weak_mat_tmp20 - weak_mat_tmp19*weak_mat_tmp4) + weak_mat_tmp30*weak_mat_tmp35;
        const s_t material4 = gu3*iso_history_qp[3] + gu5*iso_history_qp[5] + iso_history_qp[1]*weak_mat_tmp4 - weak_mat_tmp15*(gu0*weak_mat_tmp3 - gu4 + gu8 - weak_mat_tmp37) + weak_mat_tmp22*(-gu3*weak_mat_tmp19 - gu5*weak_mat_tmp31 + weak_mat_tmp34*weak_mat_tmp4) + weak_mat_tmp33*(weak_mat_tmp0*weak_mat_tmp3 - weak_mat_tmp37);
        const s_t material5 = gu3*iso_history_qp[4] + gu5*iso_history_qp[2] + gu5*weak_mat_tmp15 + iso_history_qp[5]*weak_mat_tmp4 + weak_mat_tmp22*(-gu3*weak_mat_tmp20 + gu5*weak_mat_tmp36 - weak_mat_tmp31*weak_mat_tmp4) + weak_mat_tmp35*(-gu1*gu6 + gu7*weak_mat_tmp0);
        const s_t material6 = gu6*iso_history_qp[0] + gu6*weak_mat_tmp15 + gu7*iso_history_qp[3] + iso_history_qp[4]*weak_mat_tmp3 + weak_mat_tmp22*(gu6*weak_mat_tmp18 - gu7*weak_mat_tmp19 - weak_mat_tmp20*weak_mat_tmp3) + weak_mat_tmp24*weak_mat_tmp35;
        const s_t material7 = gu6*iso_history_qp[3] + gu7*iso_history_qp[1] + gu7*weak_mat_tmp15 + iso_history_qp[5]*weak_mat_tmp3 + weak_mat_tmp22*(-gu6*weak_mat_tmp19 + gu7*weak_mat_tmp34 - weak_mat_tmp3*weak_mat_tmp31) + weak_mat_tmp26*weak_mat_tmp35;
        const s_t material8 = gu6*iso_history_qp[4] + gu7*iso_history_qp[5] + iso_history_qp[2]*weak_mat_tmp3 - weak_mat_tmp15*(weak_mat_tmp1 + weak_mat_tmp27 - weak_mat_tmp7) + weak_mat_tmp22*(-gu6*weak_mat_tmp20 - gu7*weak_mat_tmp31 + weak_mat_tmp3*weak_mat_tmp36) + weak_mat_tmp33*weak_mat_tmp8;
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

extern "C" int mooney_rivlin_prony_tet4_gradient_packed_i_msoa(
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
    const real_t C01,
    const real_t C10,
    const real_t K,
    const real_t iso_relaxation_gamma,
    const void *const RSTR iso_history,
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
        return mooney_rivlin_prony_tet4_gradient_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return mooney_rivlin_prony_tet4_gradient_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_gradient_packed_i_msoa", -1, (int)scalar_bytes);
}

template <typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_gradient_packed_two_pass_i_msoa_impl(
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
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
        const ptrdiff_t qp_stride = nelements;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          const s_t *const RSTR iso_history_q = iso_history + evb;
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
          const s_t iso_history_qp[6] = {iso_history_q[lane], iso_history_q[1 * qp_stride + lane], iso_history_q[2 * qp_stride + lane], iso_history_q[3 * qp_stride + lane], iso_history_q[4 * qp_stride + lane], iso_history_q[5 * qp_stride + lane]};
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
        const s_t weak_mat_tmp0 = gu0 + s_t(1);
        const s_t weak_mat_tmp1 = -gu8;
        const s_t weak_mat_tmp2 = gu5*gu7;
        const s_t weak_mat_tmp3 = gu8 + s_t(1);
        const s_t weak_mat_tmp4 = gu4 + s_t(1);
        const s_t weak_mat_tmp5 = gu1*gu5 - gu2*weak_mat_tmp4;
        const s_t weak_mat_tmp6 = gu2*gu3 - gu5*weak_mat_tmp0;
        const s_t weak_mat_tmp7 = gu1*gu3;
        const s_t weak_mat_tmp8 = weak_mat_tmp0*weak_mat_tmp4 - weak_mat_tmp7;
        const s_t weak_mat_tmp9 = gu6*weak_mat_tmp5 + gu7*weak_mat_tmp6 + weak_mat_tmp3*weak_mat_tmp8;
        const s_t weak_mat_tmp10 = sfem_rcbrt(weak_mat_tmp9);
        const s_t weak_mat_tmp11 = C10*pow_2(weak_mat_tmp10);
        const s_t weak_mat_tmp12 = pow_m1(weak_mat_tmp9);
        const s_t weak_mat_tmp13 = C01*weak_mat_tmp10*weak_mat_tmp12;
        const s_t weak_mat_tmp14 = s_t(2)*weak_mat_tmp11 + s_t(4)*weak_mat_tmp13;
        const s_t weak_mat_tmp15 = iso_relaxation_gamma*weak_mat_tmp14;
        const s_t weak_mat_tmp16 = pow_2(gu1) + gu4*(gu4 + s_t(2)) + pow_2(gu7);
        const s_t weak_mat_tmp17 = pow_2(gu2) + pow_2(gu5) + gu8*(gu8 + s_t(2));
        const s_t weak_mat_tmp18 = weak_mat_tmp16 + weak_mat_tmp17;
        const s_t weak_mat_tmp19 = gu1*weak_mat_tmp0 + gu3*weak_mat_tmp4 + gu6*gu7;
        const s_t weak_mat_tmp20 = gu2*weak_mat_tmp0 + gu3*gu5 + gu6*weak_mat_tmp3;
        const s_t weak_mat_tmp21 = iso_relaxation_gamma*weak_mat_tmp12;
        const s_t weak_mat_tmp22 = s_t(2)*C01*weak_mat_tmp10*weak_mat_tmp21;
        const s_t weak_mat_tmp23 = -weak_mat_tmp2 + weak_mat_tmp3*weak_mat_tmp4;
        const s_t weak_mat_tmp24 = -weak_mat_tmp5;
        const s_t weak_mat_tmp25 = gu6*weak_mat_tmp24;
        const s_t weak_mat_tmp26 = -weak_mat_tmp6;
        const s_t weak_mat_tmp27 = gu0*weak_mat_tmp4 + gu4;
        const s_t weak_mat_tmp28 = gu0*(gu0 + s_t(2)) + pow_2(gu3) + pow_2(gu6);
        const s_t weak_mat_tmp29 = weak_mat_tmp18 + weak_mat_tmp28;
        const s_t weak_mat_tmp30 = gu1*weak_mat_tmp3 - gu2*gu7;
        const s_t weak_mat_tmp31 = gu1*gu2 + gu5*weak_mat_tmp4 + gu7*weak_mat_tmp3;
        const s_t weak_mat_tmp32 = K*(gu7*weak_mat_tmp26 + gu8*(weak_mat_tmp7 + s_t(-1)) + weak_mat_tmp25 - weak_mat_tmp27*weak_mat_tmp3 + weak_mat_tmp7) - weak_mat_tmp21*(-(s_t(2) / s_t(3))*weak_mat_tmp11*weak_mat_tmp29 - (s_t(4) / s_t(3))*weak_mat_tmp13*(weak_mat_tmp16*weak_mat_tmp17 + weak_mat_tmp18*weak_mat_tmp28 - pow_2(weak_mat_tmp19) - pow_2(weak_mat_tmp20) + s_t(2)*weak_mat_tmp29 - pow_2(weak_mat_tmp31)) - weak_mat_tmp14*(-gu0*weak_mat_tmp23 + gu3*weak_mat_tmp30 - gu4*weak_mat_tmp3 - gu8 + weak_mat_tmp2 + weak_mat_tmp25));
        const s_t weak_mat_tmp33 = -weak_mat_tmp32;
        const s_t weak_mat_tmp34 = weak_mat_tmp17 + weak_mat_tmp28;
        const s_t weak_mat_tmp35 = weak_mat_tmp15 + weak_mat_tmp32;
        const s_t weak_mat_tmp36 = weak_mat_tmp16 + weak_mat_tmp28;
        const s_t weak_mat_tmp37 = gu2*gu6;
        const s_t material0 = gu1*iso_history_qp[3] + gu2*iso_history_qp[4] + iso_history_qp[0]*weak_mat_tmp0 - weak_mat_tmp15*(-gu0 + gu4*weak_mat_tmp3 - weak_mat_tmp1 - weak_mat_tmp2) + weak_mat_tmp22*(-gu1*weak_mat_tmp19 - gu2*weak_mat_tmp20 + weak_mat_tmp0*weak_mat_tmp18) + weak_mat_tmp23*weak_mat_tmp33;
        const s_t material1 = gu1*iso_history_qp[1] + gu1*weak_mat_tmp15 + gu2*iso_history_qp[5] + iso_history_qp[3]*weak_mat_tmp0 + weak_mat_tmp22*(gu1*weak_mat_tmp34 - gu2*weak_mat_tmp31 - weak_mat_tmp0*weak_mat_tmp19) + weak_mat_tmp35*(gu3*weak_mat_tmp3 - gu5*gu6);
        const s_t material2 = gu1*iso_history_qp[5] + gu2*iso_history_qp[2] + gu2*weak_mat_tmp15 + iso_history_qp[4]*weak_mat_tmp0 + weak_mat_tmp22*(-gu1*weak_mat_tmp31 + gu2*weak_mat_tmp36 - weak_mat_tmp0*weak_mat_tmp20) + weak_mat_tmp35*(-gu3*gu7 + gu6*weak_mat_tmp4);
        const s_t material3 = gu3*iso_history_qp[0] + gu3*weak_mat_tmp15 + gu5*iso_history_qp[4] + iso_history_qp[3]*weak_mat_tmp4 + weak_mat_tmp22*(gu3*weak_mat_tmp18 - gu5*weak_mat_tmp20 - weak_mat_tmp19*weak_mat_tmp4) + weak_mat_tmp30*weak_mat_tmp35;
        const s_t material4 = gu3*iso_history_qp[3] + gu5*iso_history_qp[5] + iso_history_qp[1]*weak_mat_tmp4 - weak_mat_tmp15*(gu0*weak_mat_tmp3 - gu4 + gu8 - weak_mat_tmp37) + weak_mat_tmp22*(-gu3*weak_mat_tmp19 - gu5*weak_mat_tmp31 + weak_mat_tmp34*weak_mat_tmp4) + weak_mat_tmp33*(weak_mat_tmp0*weak_mat_tmp3 - weak_mat_tmp37);
        const s_t material5 = gu3*iso_history_qp[4] + gu5*iso_history_qp[2] + gu5*weak_mat_tmp15 + iso_history_qp[5]*weak_mat_tmp4 + weak_mat_tmp22*(-gu3*weak_mat_tmp20 + gu5*weak_mat_tmp36 - weak_mat_tmp31*weak_mat_tmp4) + weak_mat_tmp35*(-gu1*gu6 + gu7*weak_mat_tmp0);
        const s_t material6 = gu6*iso_history_qp[0] + gu6*weak_mat_tmp15 + gu7*iso_history_qp[3] + iso_history_qp[4]*weak_mat_tmp3 + weak_mat_tmp22*(gu6*weak_mat_tmp18 - gu7*weak_mat_tmp19 - weak_mat_tmp20*weak_mat_tmp3) + weak_mat_tmp24*weak_mat_tmp35;
        const s_t material7 = gu6*iso_history_qp[3] + gu7*iso_history_qp[1] + gu7*weak_mat_tmp15 + iso_history_qp[5]*weak_mat_tmp3 + weak_mat_tmp22*(-gu6*weak_mat_tmp19 + gu7*weak_mat_tmp34 - weak_mat_tmp3*weak_mat_tmp31) + weak_mat_tmp26*weak_mat_tmp35;
        const s_t material8 = gu6*iso_history_qp[4] + gu7*iso_history_qp[5] + iso_history_qp[2]*weak_mat_tmp3 - weak_mat_tmp15*(weak_mat_tmp1 + weak_mat_tmp27 - weak_mat_tmp7) + weak_mat_tmp22*(-gu6*weak_mat_tmp20 - gu7*weak_mat_tmp31 + weak_mat_tmp3*weak_mat_tmp36) + weak_mat_tmp33*weak_mat_tmp8;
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

extern "C" int mooney_rivlin_prony_tet4_gradient_packed_two_pass_i_msoa(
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
    const real_t C01,
    const real_t C10,
    const real_t K,
    const real_t iso_relaxation_gamma,
    const void *const RSTR iso_history,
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
        return mooney_rivlin_prony_tet4_gradient_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return mooney_rivlin_prony_tet4_gradient_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_gradient_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_gradient_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
          const int ne = n_filled;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS};
          mooney_rivlin_prony_d3_simplex_tet4_gradient_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bout_streams);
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

extern "C" int mooney_rivlin_prony_tet4_gradient_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
        return sfem::codegen::mooney_rivlin_prony_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::mooney_rivlin_prony_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics mooney_rivlin_prony_tet4_apply_soa_diagnostics_data = {
  "mooney_rivlin_prony_tet4_apply_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  4,
  12,
  12,
  6,
  6,
  12,
  12,
  {900, 1309, 4, 0, 1, 0, 0, 0},
  {900, 1309, 4, 0, 1, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *mooney_rivlin_prony_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::mooney_rivlin_prony_tet4_apply_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_apply_packed_i_msoa_impl(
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
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
        const ptrdiff_t qp_stride = nelements;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          const s_t *const RSTR iso_history_q = iso_history + evb;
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
          const s_t iso_history_qp[6] = {iso_history_q[lane], iso_history_q[1 * qp_stride + lane], iso_history_q[2 * qp_stride + lane], iso_history_q[3 * qp_stride + lane], iso_history_q[4 * qp_stride + lane], iso_history_q[5 * qp_stride + lane]};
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
        const s_t weak_mat_tmp3 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
        const s_t weak_mat_tmp4 = s_t(2)*weak_mat_tmp0;
        const s_t weak_mat_tmp5 = weak_mat_tmp1*weak_mat_tmp2;
        const s_t weak_mat_tmp6 = -s_t(2)*weak_mat_tmp5;
        const s_t weak_mat_tmp7 = ((s_t(1) / s_t(2)))*K;
        const s_t weak_mat_tmp8 = weak_mat_tmp7*(-weak_mat_tmp4 - weak_mat_tmp6);
        const s_t weak_mat_tmp9 = gu3*weak_mat_tmp2;
        const s_t weak_mat_tmp10 = gu6*weak_mat_tmp1;
        const s_t weak_mat_tmp11 = gu0 + s_t(1);
        const s_t weak_mat_tmp12 = gu1*gu5*gu6 - gu1*weak_mat_tmp9 + gu2*gu3*gu7 - gu2*weak_mat_tmp10 - weak_mat_tmp0*weak_mat_tmp11 + weak_mat_tmp1*weak_mat_tmp11*weak_mat_tmp2;
        const s_t weak_mat_tmp13 = sfem_rcbrt(weak_mat_tmp12);
        const s_t weak_mat_tmp14 = pow_2(weak_mat_tmp13);
        const s_t weak_mat_tmp15 = s_t(2)*weak_mat_tmp14;
        const s_t weak_mat_tmp16 = ((s_t(2) / s_t(3)))*weak_mat_tmp0 - (s_t(2) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp17 = weak_mat_tmp14*weak_mat_tmp16;
        const s_t weak_mat_tmp18 = pow_m1(weak_mat_tmp12);
        const s_t weak_mat_tmp19 = weak_mat_tmp11*weak_mat_tmp18;
        const s_t weak_mat_tmp20 = ((s_t(5) / s_t(3)))*weak_mat_tmp0 - (s_t(5) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp21 = pow_2(gu3);
        const s_t weak_mat_tmp22 = pow_2(gu6);
        const s_t weak_mat_tmp23 = pow_2(weak_mat_tmp11);
        const s_t weak_mat_tmp24 = weak_mat_tmp21 + weak_mat_tmp22 + weak_mat_tmp23;
        const s_t weak_mat_tmp25 = pow_2(gu1);
        const s_t weak_mat_tmp26 = pow_2(gu7);
        const s_t weak_mat_tmp27 = pow_2(weak_mat_tmp1);
        const s_t weak_mat_tmp28 = weak_mat_tmp25 + weak_mat_tmp26 + weak_mat_tmp27;
        const s_t weak_mat_tmp29 = pow_2(gu2);
        const s_t weak_mat_tmp30 = pow_2(gu5);
        const s_t weak_mat_tmp31 = pow_2(weak_mat_tmp2);
        const s_t weak_mat_tmp32 = weak_mat_tmp29 + weak_mat_tmp30 + weak_mat_tmp31;
        const s_t weak_mat_tmp33 = weak_mat_tmp24 + weak_mat_tmp28 + weak_mat_tmp32;
        const s_t weak_mat_tmp34 = pow_m2(weak_mat_tmp12);
        const s_t weak_mat_tmp35 = weak_mat_tmp33*weak_mat_tmp34;
        const s_t weak_mat_tmp36 = weak_mat_tmp17*weak_mat_tmp35;
        const s_t weak_mat_tmp37 = s_t(2)*weak_mat_tmp30;
        const s_t weak_mat_tmp38 = s_t(2)*weak_mat_tmp31;
        const s_t weak_mat_tmp39 = weak_mat_tmp37 + weak_mat_tmp38;
        const s_t weak_mat_tmp40 = s_t(2)*weak_mat_tmp26;
        const s_t weak_mat_tmp41 = s_t(2)*weak_mat_tmp27;
        const s_t weak_mat_tmp42 = weak_mat_tmp40 + weak_mat_tmp41;
        const s_t weak_mat_tmp43 = weak_mat_tmp13*weak_mat_tmp18;
        const s_t weak_mat_tmp44 = ((s_t(4) / s_t(3)))*weak_mat_tmp0 - (s_t(4) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp45 = gu6*gu7;
        const s_t weak_mat_tmp46 = gu1*weak_mat_tmp11;
        const s_t weak_mat_tmp47 = gu3*weak_mat_tmp1;
        const s_t weak_mat_tmp48 = weak_mat_tmp45 + weak_mat_tmp46 + weak_mat_tmp47;
        const s_t weak_mat_tmp49 = s_t(2)*gu1;
        const s_t weak_mat_tmp50 = gu3*gu5;
        const s_t weak_mat_tmp51 = gu2*weak_mat_tmp11;
        const s_t weak_mat_tmp52 = gu6*weak_mat_tmp2;
        const s_t weak_mat_tmp53 = weak_mat_tmp50 + weak_mat_tmp51 + weak_mat_tmp52;
        const s_t weak_mat_tmp54 = s_t(2)*gu2;
        const s_t weak_mat_tmp55 = s_t(2)*weak_mat_tmp11;
        const s_t weak_mat_tmp56 = weak_mat_tmp13*weak_mat_tmp34;
        const s_t weak_mat_tmp57 = weak_mat_tmp56*(s_t(2)*weak_mat_tmp11*weak_mat_tmp33 - weak_mat_tmp24*weak_mat_tmp55 - weak_mat_tmp48*weak_mat_tmp49 - weak_mat_tmp53*weak_mat_tmp54);
        const s_t weak_mat_tmp58 = ((s_t(7) / s_t(3)))*weak_mat_tmp0 - (s_t(7) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp59 = gu1*gu2;
        const s_t weak_mat_tmp60 = gu5*weak_mat_tmp1;
        const s_t weak_mat_tmp61 = gu7*weak_mat_tmp2;
        const s_t weak_mat_tmp62 = weak_mat_tmp59 + weak_mat_tmp60 + weak_mat_tmp61;
        const s_t weak_mat_tmp63 = -(s_t(1) / s_t(2))*pow_2(weak_mat_tmp24) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp28) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp32) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp33) - pow_2(weak_mat_tmp48) - pow_2(weak_mat_tmp53) - pow_2(weak_mat_tmp62);
        const s_t weak_mat_tmp64 = weak_mat_tmp13*weak_mat_tmp63/pow_3(weak_mat_tmp12);
        const s_t weak_mat_tmp65 = weak_mat_tmp44*weak_mat_tmp64;
        const s_t weak_mat_tmp66 = gu1*weak_mat_tmp2;
        const s_t weak_mat_tmp67 = gu2*gu7 - weak_mat_tmp66;
        const s_t weak_mat_tmp68 = gu2*gu7;
        const s_t weak_mat_tmp69 = ((s_t(5) / s_t(3)))*weak_mat_tmp66 - (s_t(5) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp70 = weak_mat_tmp15*weak_mat_tmp16;
        const s_t weak_mat_tmp71 = weak_mat_tmp18*weak_mat_tmp70;
        const s_t weak_mat_tmp72 = ((s_t(2) / s_t(3)))*weak_mat_tmp66 - (s_t(2) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp73 = weak_mat_tmp15*weak_mat_tmp19;
        const s_t weak_mat_tmp74 = gu3*weak_mat_tmp71 + weak_mat_tmp72*weak_mat_tmp73;
        const s_t weak_mat_tmp75 = ((s_t(7) / s_t(3)))*weak_mat_tmp66 - (s_t(7) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp76 = gu5*weak_mat_tmp54;
        const s_t weak_mat_tmp77 = weak_mat_tmp1*weak_mat_tmp49;
        const s_t weak_mat_tmp78 = ((s_t(4) / s_t(3)))*weak_mat_tmp66 - (s_t(4) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp79 = s_t(2)*gu3;
        const s_t weak_mat_tmp80 = s_t(2)*gu5;
        const s_t weak_mat_tmp81 = s_t(2)*weak_mat_tmp1;
        const s_t weak_mat_tmp82 = s_t(2)*gu3*weak_mat_tmp33 - weak_mat_tmp24*weak_mat_tmp79 - weak_mat_tmp48*weak_mat_tmp81 - weak_mat_tmp53*weak_mat_tmp80;
        const s_t weak_mat_tmp83 = weak_mat_tmp44*weak_mat_tmp56;
        const s_t weak_mat_tmp84 = weak_mat_tmp43*(-weak_mat_tmp76 - weak_mat_tmp77) + weak_mat_tmp57*weak_mat_tmp78 + weak_mat_tmp82*weak_mat_tmp83;
        const s_t weak_mat_tmp85 = gu1*gu5;
        const s_t weak_mat_tmp86 = gu2*weak_mat_tmp1;
        const s_t weak_mat_tmp87 = weak_mat_tmp85 - weak_mat_tmp86;
        const s_t weak_mat_tmp88 = ((s_t(5) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp89 = ((s_t(2) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp90 = gu6*weak_mat_tmp71 + weak_mat_tmp73*weak_mat_tmp89;
        const s_t weak_mat_tmp91 = ((s_t(7) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp92 = gu7*weak_mat_tmp49;
        const s_t weak_mat_tmp93 = weak_mat_tmp2*weak_mat_tmp54;
        const s_t weak_mat_tmp94 = ((s_t(4) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp95 = s_t(2)*gu6;
        const s_t weak_mat_tmp96 = s_t(2)*gu7;
        const s_t weak_mat_tmp97 = s_t(2)*weak_mat_tmp2;
        const s_t weak_mat_tmp98 = s_t(2)*gu6*weak_mat_tmp33 - weak_mat_tmp24*weak_mat_tmp95 - weak_mat_tmp48*weak_mat_tmp96 - weak_mat_tmp53*weak_mat_tmp97;
        const s_t weak_mat_tmp99 = weak_mat_tmp43*(-weak_mat_tmp92 - weak_mat_tmp93) + weak_mat_tmp57*weak_mat_tmp94 + weak_mat_tmp83*weak_mat_tmp98;
        const s_t weak_mat_tmp100 = gu5*gu6 - weak_mat_tmp9;
        const s_t weak_mat_tmp101 = gu5*gu6;
        const s_t weak_mat_tmp102 = -(s_t(5) / s_t(3))*weak_mat_tmp101 + ((s_t(5) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp103 = gu1*weak_mat_tmp18;
        const s_t weak_mat_tmp104 = -(s_t(2) / s_t(3))*weak_mat_tmp101 + ((s_t(2) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp105 = weak_mat_tmp103*weak_mat_tmp70 + weak_mat_tmp104*weak_mat_tmp73;
        const s_t weak_mat_tmp106 = -(s_t(7) / s_t(3))*weak_mat_tmp101 + ((s_t(7) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp107 = s_t(2)*weak_mat_tmp45;
        const s_t weak_mat_tmp108 = s_t(2)*weak_mat_tmp47;
        const s_t weak_mat_tmp109 = -(s_t(4) / s_t(3))*weak_mat_tmp101 + ((s_t(4) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp110 = s_t(2)*gu1*weak_mat_tmp33 - weak_mat_tmp28*weak_mat_tmp49 - weak_mat_tmp48*weak_mat_tmp55 - weak_mat_tmp54*weak_mat_tmp62;
        const s_t weak_mat_tmp111 = weak_mat_tmp109*weak_mat_tmp57 + weak_mat_tmp110*weak_mat_tmp83 + weak_mat_tmp43*(-weak_mat_tmp107 - weak_mat_tmp108);
        const s_t weak_mat_tmp112 = gu3*gu7;
        const s_t weak_mat_tmp113 = -weak_mat_tmp10 + weak_mat_tmp112;
        const s_t weak_mat_tmp114 = ((s_t(5) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp115 = ((s_t(2) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp116 = gu2*weak_mat_tmp71 + weak_mat_tmp115*weak_mat_tmp73;
        const s_t weak_mat_tmp117 = ((s_t(7) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp118 = s_t(2)*weak_mat_tmp50;
        const s_t weak_mat_tmp119 = s_t(2)*weak_mat_tmp52;
        const s_t weak_mat_tmp120 = ((s_t(4) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp121 = s_t(2)*gu2*weak_mat_tmp33 - weak_mat_tmp32*weak_mat_tmp54 - weak_mat_tmp49*weak_mat_tmp62 - weak_mat_tmp53*weak_mat_tmp55;
        const s_t weak_mat_tmp122 = weak_mat_tmp120*weak_mat_tmp57 + weak_mat_tmp121*weak_mat_tmp83 + weak_mat_tmp43*(-weak_mat_tmp118 - weak_mat_tmp119);
        const s_t weak_mat_tmp123 = gu1*gu6;
        const s_t weak_mat_tmp124 = gu7*weak_mat_tmp11;
        const s_t weak_mat_tmp125 = weak_mat_tmp123 - weak_mat_tmp124;
        const s_t weak_mat_tmp126 = gu0*gu4;
        const s_t weak_mat_tmp127 = gu1*gu3;
        const s_t weak_mat_tmp128 = gu2*gu6;
        const s_t weak_mat_tmp129 = K*(gu0*gu8 - gu0*weak_mat_tmp0 + gu0 + gu1*weak_mat_tmp101 + gu2*weak_mat_tmp112 + gu4*gu8 - gu4*weak_mat_tmp128 + gu4 + gu8*weak_mat_tmp126 - gu8*weak_mat_tmp127 + gu8 - weak_mat_tmp0 + weak_mat_tmp126 - weak_mat_tmp127 - weak_mat_tmp128);
        const s_t weak_mat_tmp130 = gu7*weak_mat_tmp129;
        const s_t weak_mat_tmp131 = -weak_mat_tmp130;
        const s_t weak_mat_tmp132 = ((s_t(5) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(5) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp133 = ((s_t(2) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(2) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp134 = ((s_t(2) / s_t(3)))*weak_mat_tmp14*weak_mat_tmp33;
        const s_t weak_mat_tmp135 = weak_mat_tmp134*weak_mat_tmp18;
        const s_t weak_mat_tmp136 = gu7*weak_mat_tmp135;
        const s_t weak_mat_tmp137 = gu5*weak_mat_tmp71 + weak_mat_tmp133*weak_mat_tmp73 + weak_mat_tmp136;
        const s_t weak_mat_tmp138 = ((s_t(7) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(7) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp139 = gu2*gu3;
        const s_t weak_mat_tmp140 = s_t(2)*weak_mat_tmp139;
        const s_t weak_mat_tmp141 = ((s_t(4) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(4) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp142 = s_t(2)*gu5*weak_mat_tmp33 - weak_mat_tmp32*weak_mat_tmp80 - weak_mat_tmp53*weak_mat_tmp79 - weak_mat_tmp62*weak_mat_tmp81;
        const s_t weak_mat_tmp143 = ((s_t(4) / s_t(3)))*weak_mat_tmp56*weak_mat_tmp63;
        const s_t weak_mat_tmp144 = gu7*weak_mat_tmp143;
        const s_t weak_mat_tmp145 = weak_mat_tmp141*weak_mat_tmp57 + weak_mat_tmp142*weak_mat_tmp83 + weak_mat_tmp144 + weak_mat_tmp43*(s_t(4)*gu5*weak_mat_tmp11 - weak_mat_tmp140);
        const s_t weak_mat_tmp146 = gu5*weak_mat_tmp11;
        const s_t weak_mat_tmp147 = weak_mat_tmp139 - weak_mat_tmp146;
        const s_t weak_mat_tmp148 = gu5*weak_mat_tmp129;
        const s_t weak_mat_tmp149 = -weak_mat_tmp148;
        const s_t weak_mat_tmp150 = ((s_t(5) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(5) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp151 = ((s_t(2) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(2) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp152 = gu5*weak_mat_tmp135;
        const s_t weak_mat_tmp153 = gu7*weak_mat_tmp71 + weak_mat_tmp151*weak_mat_tmp73 + weak_mat_tmp152;
        const s_t weak_mat_tmp154 = ((s_t(7) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(7) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp155 = s_t(2)*weak_mat_tmp123;
        const s_t weak_mat_tmp156 = ((s_t(4) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(4) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp157 = s_t(2)*gu7*weak_mat_tmp33 - weak_mat_tmp28*weak_mat_tmp96 - weak_mat_tmp48*weak_mat_tmp95 - weak_mat_tmp62*weak_mat_tmp97;
        const s_t weak_mat_tmp158 = gu5*weak_mat_tmp143;
        const s_t weak_mat_tmp159 = weak_mat_tmp156*weak_mat_tmp57 + weak_mat_tmp157*weak_mat_tmp83 + weak_mat_tmp158 + weak_mat_tmp43*(s_t(4)*gu7*weak_mat_tmp11 - weak_mat_tmp155);
        const s_t weak_mat_tmp160 = weak_mat_tmp11*weak_mat_tmp2 - weak_mat_tmp128;
        const s_t weak_mat_tmp161 = weak_mat_tmp129*weak_mat_tmp2;
        const s_t weak_mat_tmp162 = weak_mat_tmp11*weak_mat_tmp2;
        const s_t weak_mat_tmp163 = ((s_t(5) / s_t(3)))*weak_mat_tmp128 - (s_t(5) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp164 = ((s_t(2) / s_t(3)))*weak_mat_tmp128 - (s_t(2) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp165 = weak_mat_tmp18*weak_mat_tmp2;
        const s_t weak_mat_tmp166 = weak_mat_tmp134*weak_mat_tmp165;
        const s_t weak_mat_tmp167 = weak_mat_tmp1*weak_mat_tmp71 + weak_mat_tmp164*weak_mat_tmp73 - weak_mat_tmp166;
        const s_t weak_mat_tmp168 = ((s_t(7) / s_t(3)))*weak_mat_tmp128 - (s_t(7) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp169 = s_t(2)*weak_mat_tmp127;
        const s_t weak_mat_tmp170 = ((s_t(4) / s_t(3)))*weak_mat_tmp128 - (s_t(4) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp171 = s_t(2)*weak_mat_tmp1*weak_mat_tmp33 - weak_mat_tmp28*weak_mat_tmp81 - weak_mat_tmp48*weak_mat_tmp79 - weak_mat_tmp62*weak_mat_tmp80;
        const s_t weak_mat_tmp172 = weak_mat_tmp143*weak_mat_tmp2;
        const s_t weak_mat_tmp173 = weak_mat_tmp170*weak_mat_tmp57 + weak_mat_tmp171*weak_mat_tmp83 - weak_mat_tmp172 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp1*weak_mat_tmp11 - weak_mat_tmp169);
        const s_t weak_mat_tmp174 = weak_mat_tmp1*weak_mat_tmp11 - weak_mat_tmp127;
        const s_t weak_mat_tmp175 = weak_mat_tmp1*weak_mat_tmp129;
        const s_t weak_mat_tmp176 = weak_mat_tmp1*weak_mat_tmp11;
        const s_t weak_mat_tmp177 = ((s_t(5) / s_t(3)))*weak_mat_tmp127 - (s_t(5) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp178 = ((s_t(2) / s_t(3)))*weak_mat_tmp127 - (s_t(2) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp179 = weak_mat_tmp1*weak_mat_tmp135;
        const s_t weak_mat_tmp180 = weak_mat_tmp178*weak_mat_tmp73 - weak_mat_tmp179 + weak_mat_tmp2*weak_mat_tmp71;
        const s_t weak_mat_tmp181 = ((s_t(7) / s_t(3)))*weak_mat_tmp127 - (s_t(7) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp182 = s_t(2)*weak_mat_tmp128;
        const s_t weak_mat_tmp183 = ((s_t(4) / s_t(3)))*weak_mat_tmp127 - (s_t(4) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp184 = s_t(2)*weak_mat_tmp2*weak_mat_tmp33 - weak_mat_tmp32*weak_mat_tmp97 - weak_mat_tmp53*weak_mat_tmp95 - weak_mat_tmp62*weak_mat_tmp96;
        const s_t weak_mat_tmp185 = weak_mat_tmp1*weak_mat_tmp143;
        const s_t weak_mat_tmp186 = weak_mat_tmp183*weak_mat_tmp57 + weak_mat_tmp184*weak_mat_tmp83 - weak_mat_tmp185 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp11*weak_mat_tmp2 - weak_mat_tmp182);
        const s_t weak_mat_tmp187 = -s_t(2)*weak_mat_tmp101;
        const s_t weak_mat_tmp188 = s_t(2)*weak_mat_tmp9;
        const s_t weak_mat_tmp189 = weak_mat_tmp7*(-weak_mat_tmp187 - weak_mat_tmp188);
        const s_t weak_mat_tmp190 = weak_mat_tmp104*weak_mat_tmp14;
        const s_t weak_mat_tmp191 = weak_mat_tmp190*weak_mat_tmp35;
        const s_t weak_mat_tmp192 = s_t(2)*weak_mat_tmp21;
        const s_t weak_mat_tmp193 = s_t(2)*weak_mat_tmp22;
        const s_t weak_mat_tmp194 = weak_mat_tmp192 + weak_mat_tmp193;
        const s_t weak_mat_tmp195 = weak_mat_tmp110*weak_mat_tmp56;
        const s_t weak_mat_tmp196 = weak_mat_tmp109*weak_mat_tmp64;
        const s_t weak_mat_tmp197 = weak_mat_tmp103*weak_mat_tmp15;
        const s_t weak_mat_tmp198 = weak_mat_tmp104*weak_mat_tmp15;
        const s_t weak_mat_tmp199 = weak_mat_tmp18*weak_mat_tmp198;
        const s_t weak_mat_tmp200 = gu7*weak_mat_tmp199 + weak_mat_tmp151*weak_mat_tmp197;
        const s_t weak_mat_tmp201 = gu6*weak_mat_tmp55;
        const s_t weak_mat_tmp202 = weak_mat_tmp109*weak_mat_tmp56;
        const s_t weak_mat_tmp203 = weak_mat_tmp156*weak_mat_tmp195 + weak_mat_tmp157*weak_mat_tmp202 + weak_mat_tmp43*(-weak_mat_tmp201 - weak_mat_tmp93);
        const s_t weak_mat_tmp204 = gu2*weak_mat_tmp18;
        const s_t weak_mat_tmp205 = weak_mat_tmp115*weak_mat_tmp197 + weak_mat_tmp198*weak_mat_tmp204;
        const s_t weak_mat_tmp206 = s_t(2)*weak_mat_tmp60;
        const s_t weak_mat_tmp207 = s_t(2)*weak_mat_tmp61;
        const s_t weak_mat_tmp208 = weak_mat_tmp120*weak_mat_tmp195 + weak_mat_tmp121*weak_mat_tmp202 + weak_mat_tmp43*(-weak_mat_tmp206 - weak_mat_tmp207);
        const s_t weak_mat_tmp209 = weak_mat_tmp1*weak_mat_tmp199 + weak_mat_tmp164*weak_mat_tmp197;
        const s_t weak_mat_tmp210 = gu3*weak_mat_tmp55;
        const s_t weak_mat_tmp211 = weak_mat_tmp170*weak_mat_tmp195 + weak_mat_tmp171*weak_mat_tmp202 + weak_mat_tmp43*(-weak_mat_tmp210 - weak_mat_tmp76);
        const s_t weak_mat_tmp212 = gu6*weak_mat_tmp129;
        const s_t weak_mat_tmp213 = gu6*weak_mat_tmp135;
        const s_t weak_mat_tmp214 = gu5*weak_mat_tmp199 + weak_mat_tmp133*weak_mat_tmp197 - weak_mat_tmp213;
        const s_t weak_mat_tmp215 = -s_t(2)*weak_mat_tmp86;
        const s_t weak_mat_tmp216 = gu6*weak_mat_tmp143;
        const s_t weak_mat_tmp217 = weak_mat_tmp141*weak_mat_tmp195 + weak_mat_tmp142*weak_mat_tmp202 - weak_mat_tmp216 + weak_mat_tmp43*(weak_mat_tmp215 + s_t(4)*weak_mat_tmp85);
        const s_t weak_mat_tmp218 = gu6*weak_mat_tmp199 - weak_mat_tmp152 + weak_mat_tmp197*weak_mat_tmp89;
        const s_t weak_mat_tmp219 = -s_t(2)*weak_mat_tmp124;
        const s_t weak_mat_tmp220 = -weak_mat_tmp158 + weak_mat_tmp195*weak_mat_tmp94 + weak_mat_tmp202*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp123 + weak_mat_tmp219);
        const s_t weak_mat_tmp221 = -weak_mat_tmp161;
        const s_t weak_mat_tmp222 = gu3*weak_mat_tmp199 + weak_mat_tmp166 + weak_mat_tmp197*weak_mat_tmp72;
        const s_t weak_mat_tmp223 = -s_t(2)*weak_mat_tmp176;
        const s_t weak_mat_tmp224 = weak_mat_tmp172 + weak_mat_tmp195*weak_mat_tmp78 + weak_mat_tmp202*weak_mat_tmp82 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp127 + weak_mat_tmp223);
        const s_t weak_mat_tmp225 = gu3*weak_mat_tmp129;
        const s_t weak_mat_tmp226 = -weak_mat_tmp225;
        const s_t weak_mat_tmp227 = gu3*weak_mat_tmp135;
        const s_t weak_mat_tmp228 = weak_mat_tmp165*weak_mat_tmp198 + weak_mat_tmp178*weak_mat_tmp197 + weak_mat_tmp227;
        const s_t weak_mat_tmp229 = -s_t(2)*weak_mat_tmp68;
        const s_t weak_mat_tmp230 = gu3*weak_mat_tmp143;
        const s_t weak_mat_tmp231 = weak_mat_tmp183*weak_mat_tmp195 + weak_mat_tmp184*weak_mat_tmp202 + weak_mat_tmp230 + weak_mat_tmp43*(weak_mat_tmp229 + s_t(4)*weak_mat_tmp66);
        const s_t weak_mat_tmp232 = s_t(2)*weak_mat_tmp112;
        const s_t weak_mat_tmp233 = -s_t(2)*weak_mat_tmp10;
        const s_t weak_mat_tmp234 = weak_mat_tmp7*(weak_mat_tmp232 + weak_mat_tmp233);
        const s_t weak_mat_tmp235 = weak_mat_tmp115*weak_mat_tmp14;
        const s_t weak_mat_tmp236 = weak_mat_tmp235*weak_mat_tmp35;
        const s_t weak_mat_tmp237 = weak_mat_tmp121*weak_mat_tmp56;
        const s_t weak_mat_tmp238 = weak_mat_tmp120*weak_mat_tmp64;
        const s_t weak_mat_tmp239 = weak_mat_tmp15*weak_mat_tmp204;
        const s_t weak_mat_tmp240 = weak_mat_tmp115*weak_mat_tmp15;
        const s_t weak_mat_tmp241 = weak_mat_tmp18*weak_mat_tmp240;
        const s_t weak_mat_tmp242 = gu5*weak_mat_tmp241 + weak_mat_tmp133*weak_mat_tmp239;
        const s_t weak_mat_tmp243 = weak_mat_tmp120*weak_mat_tmp56;
        const s_t weak_mat_tmp244 = weak_mat_tmp141*weak_mat_tmp237 + weak_mat_tmp142*weak_mat_tmp243 + weak_mat_tmp43*(-weak_mat_tmp210 - weak_mat_tmp77);
        const s_t weak_mat_tmp245 = weak_mat_tmp165*weak_mat_tmp240 + weak_mat_tmp178*weak_mat_tmp239;
        const s_t weak_mat_tmp246 = weak_mat_tmp183*weak_mat_tmp237 + weak_mat_tmp184*weak_mat_tmp243 + weak_mat_tmp43*(-weak_mat_tmp201 - weak_mat_tmp92);
        const s_t weak_mat_tmp247 = gu3*weak_mat_tmp18;
        const s_t weak_mat_tmp248 = -weak_mat_tmp136 + weak_mat_tmp239*weak_mat_tmp72 + weak_mat_tmp240*weak_mat_tmp247;
        const s_t weak_mat_tmp249 = -s_t(2)*weak_mat_tmp146;
        const s_t weak_mat_tmp250 = -weak_mat_tmp144 + weak_mat_tmp237*weak_mat_tmp78 + weak_mat_tmp243*weak_mat_tmp82 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp139 + weak_mat_tmp249);
        const s_t weak_mat_tmp251 = gu7*weak_mat_tmp241 + weak_mat_tmp151*weak_mat_tmp239 - weak_mat_tmp227;
        const s_t weak_mat_tmp252 = s_t(2)*weak_mat_tmp66;
        const s_t weak_mat_tmp253 = weak_mat_tmp156*weak_mat_tmp237 + weak_mat_tmp157*weak_mat_tmp243 - weak_mat_tmp230 + weak_mat_tmp43*(s_t(4)*gu2*gu7 - weak_mat_tmp252);
        const s_t weak_mat_tmp254 = -weak_mat_tmp175;
        const s_t weak_mat_tmp255 = gu6*weak_mat_tmp241 + weak_mat_tmp179 + weak_mat_tmp239*weak_mat_tmp89;
        const s_t weak_mat_tmp256 = -s_t(2)*weak_mat_tmp162;
        const s_t weak_mat_tmp257 = weak_mat_tmp185 + weak_mat_tmp237*weak_mat_tmp94 + weak_mat_tmp243*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp128 + weak_mat_tmp256);
        const s_t weak_mat_tmp258 = -weak_mat_tmp212;
        const s_t weak_mat_tmp259 = weak_mat_tmp1*weak_mat_tmp241 + weak_mat_tmp164*weak_mat_tmp239 + weak_mat_tmp213;
        const s_t weak_mat_tmp260 = s_t(2)*weak_mat_tmp85;
        const s_t weak_mat_tmp261 = weak_mat_tmp170*weak_mat_tmp237 + weak_mat_tmp171*weak_mat_tmp243 + weak_mat_tmp216 + weak_mat_tmp43*(s_t(4)*gu2*weak_mat_tmp1 - weak_mat_tmp260);
        const s_t weak_mat_tmp262 = weak_mat_tmp7*(-weak_mat_tmp229 - weak_mat_tmp252);
        const s_t weak_mat_tmp263 = weak_mat_tmp14*weak_mat_tmp72;
        const s_t weak_mat_tmp264 = weak_mat_tmp263*weak_mat_tmp35;
        const s_t weak_mat_tmp265 = s_t(2)*weak_mat_tmp29;
        const s_t weak_mat_tmp266 = weak_mat_tmp265 + weak_mat_tmp38;
        const s_t weak_mat_tmp267 = s_t(2)*weak_mat_tmp25;
        const s_t weak_mat_tmp268 = weak_mat_tmp267 + weak_mat_tmp40;
        const s_t weak_mat_tmp269 = weak_mat_tmp56*weak_mat_tmp78;
        const s_t weak_mat_tmp270 = weak_mat_tmp64*weak_mat_tmp78;
        const s_t weak_mat_tmp271 = weak_mat_tmp15*weak_mat_tmp247;
        const s_t weak_mat_tmp272 = weak_mat_tmp15*weak_mat_tmp72;
        const s_t weak_mat_tmp273 = weak_mat_tmp18*weak_mat_tmp272;
        const s_t weak_mat_tmp274 = gu6*weak_mat_tmp273 + weak_mat_tmp271*weak_mat_tmp89;
        const s_t weak_mat_tmp275 = weak_mat_tmp2*weak_mat_tmp80;
        const s_t weak_mat_tmp276 = gu7*weak_mat_tmp81;
        const s_t weak_mat_tmp277 = weak_mat_tmp56*weak_mat_tmp82;
        const s_t weak_mat_tmp278 = weak_mat_tmp269*weak_mat_tmp98 + weak_mat_tmp277*weak_mat_tmp94 + weak_mat_tmp43*(-weak_mat_tmp275 - weak_mat_tmp276);
        const s_t weak_mat_tmp279 = gu5*weak_mat_tmp273 + weak_mat_tmp133*weak_mat_tmp271;
        const s_t weak_mat_tmp280 = s_t(2)*weak_mat_tmp51;
        const s_t weak_mat_tmp281 = weak_mat_tmp141*weak_mat_tmp277 + weak_mat_tmp142*weak_mat_tmp269 + weak_mat_tmp43*(-weak_mat_tmp119 - weak_mat_tmp280);
        const s_t weak_mat_tmp282 = weak_mat_tmp1*weak_mat_tmp18;
        const s_t weak_mat_tmp283 = weak_mat_tmp164*weak_mat_tmp271 + weak_mat_tmp272*weak_mat_tmp282;
        const s_t weak_mat_tmp284 = s_t(2)*weak_mat_tmp46;
        const s_t weak_mat_tmp285 = weak_mat_tmp170*weak_mat_tmp277 + weak_mat_tmp171*weak_mat_tmp269 + weak_mat_tmp43*(-weak_mat_tmp107 - weak_mat_tmp284);
        const s_t weak_mat_tmp286 = gu2*weak_mat_tmp129;
        const s_t weak_mat_tmp287 = gu2*weak_mat_tmp135;
        const s_t weak_mat_tmp288 = gu7*weak_mat_tmp273 + weak_mat_tmp151*weak_mat_tmp271 - weak_mat_tmp287;
        const s_t weak_mat_tmp289 = gu2*weak_mat_tmp143;
        const s_t weak_mat_tmp290 = weak_mat_tmp156*weak_mat_tmp277 + weak_mat_tmp157*weak_mat_tmp269 - weak_mat_tmp289 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp112 + weak_mat_tmp233);
        const s_t weak_mat_tmp291 = gu1*weak_mat_tmp129;
        const s_t weak_mat_tmp292 = -weak_mat_tmp291;
        const s_t weak_mat_tmp293 = weak_mat_tmp103*weak_mat_tmp134;
        const s_t weak_mat_tmp294 = weak_mat_tmp165*weak_mat_tmp272 + weak_mat_tmp178*weak_mat_tmp271 + weak_mat_tmp293;
        const s_t weak_mat_tmp295 = gu1*weak_mat_tmp143;
        const s_t weak_mat_tmp296 = weak_mat_tmp183*weak_mat_tmp277 + weak_mat_tmp184*weak_mat_tmp269 + weak_mat_tmp295 + weak_mat_tmp43*(weak_mat_tmp187 + s_t(4)*weak_mat_tmp9);
        const s_t weak_mat_tmp297 = weak_mat_tmp7*(-weak_mat_tmp182 - weak_mat_tmp256);
        const s_t weak_mat_tmp298 = weak_mat_tmp14*weak_mat_tmp164;
        const s_t weak_mat_tmp299 = weak_mat_tmp298*weak_mat_tmp35;
        const s_t weak_mat_tmp300 = s_t(2)*weak_mat_tmp23;
        const s_t weak_mat_tmp301 = weak_mat_tmp193 + weak_mat_tmp300;
        const s_t weak_mat_tmp302 = weak_mat_tmp171*weak_mat_tmp56;
        const s_t weak_mat_tmp303 = weak_mat_tmp170*weak_mat_tmp64;
        const s_t weak_mat_tmp304 = weak_mat_tmp15*weak_mat_tmp164;
        const s_t weak_mat_tmp305 = weak_mat_tmp18*weak_mat_tmp304;
        const s_t weak_mat_tmp306 = weak_mat_tmp15*weak_mat_tmp282;
        const s_t weak_mat_tmp307 = gu7*weak_mat_tmp305 + weak_mat_tmp151*weak_mat_tmp306;
        const s_t weak_mat_tmp308 = gu6*weak_mat_tmp79;
        const s_t weak_mat_tmp309 = weak_mat_tmp170*weak_mat_tmp56;
        const s_t weak_mat_tmp310 = weak_mat_tmp156*weak_mat_tmp302 + weak_mat_tmp157*weak_mat_tmp309 + weak_mat_tmp43*(-weak_mat_tmp275 - weak_mat_tmp308);
        const s_t weak_mat_tmp311 = gu5*weak_mat_tmp18;
        const s_t weak_mat_tmp312 = weak_mat_tmp133*weak_mat_tmp306 + weak_mat_tmp304*weak_mat_tmp311;
        const s_t weak_mat_tmp313 = s_t(2)*weak_mat_tmp59;
        const s_t weak_mat_tmp314 = weak_mat_tmp141*weak_mat_tmp302 + weak_mat_tmp142*weak_mat_tmp309 + weak_mat_tmp43*(-weak_mat_tmp207 - weak_mat_tmp313);
        const s_t weak_mat_tmp315 = -weak_mat_tmp286;
        const s_t weak_mat_tmp316 = gu6*weak_mat_tmp305 + weak_mat_tmp287 + weak_mat_tmp306*weak_mat_tmp89;
        const s_t weak_mat_tmp317 = weak_mat_tmp289 + weak_mat_tmp302*weak_mat_tmp94 + weak_mat_tmp309*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*gu6*weak_mat_tmp1 - weak_mat_tmp232);
        const s_t weak_mat_tmp318 = weak_mat_tmp11*weak_mat_tmp129;
        const s_t weak_mat_tmp319 = weak_mat_tmp134*weak_mat_tmp19;
        const s_t weak_mat_tmp320 = weak_mat_tmp165*weak_mat_tmp304 + weak_mat_tmp178*weak_mat_tmp306 - weak_mat_tmp319;
        const s_t weak_mat_tmp321 = weak_mat_tmp11*weak_mat_tmp143;
        const s_t weak_mat_tmp322 = weak_mat_tmp183*weak_mat_tmp302 + weak_mat_tmp184*weak_mat_tmp309 - weak_mat_tmp321 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp1*weak_mat_tmp2 - weak_mat_tmp4);
        const s_t weak_mat_tmp323 = weak_mat_tmp7*(weak_mat_tmp155 + weak_mat_tmp219);
        const s_t weak_mat_tmp324 = weak_mat_tmp133*weak_mat_tmp14;
        const s_t weak_mat_tmp325 = weak_mat_tmp324*weak_mat_tmp35;
        const s_t weak_mat_tmp326 = weak_mat_tmp142*weak_mat_tmp56;
        const s_t weak_mat_tmp327 = weak_mat_tmp141*weak_mat_tmp64;
        const s_t weak_mat_tmp328 = weak_mat_tmp15*weak_mat_tmp311;
        const s_t weak_mat_tmp329 = weak_mat_tmp133*weak_mat_tmp15;
        const s_t weak_mat_tmp330 = weak_mat_tmp165*weak_mat_tmp329 + weak_mat_tmp178*weak_mat_tmp328;
        const s_t weak_mat_tmp331 = weak_mat_tmp141*weak_mat_tmp56;
        const s_t weak_mat_tmp332 = weak_mat_tmp183*weak_mat_tmp326 + weak_mat_tmp184*weak_mat_tmp331 + weak_mat_tmp43*(-weak_mat_tmp276 - weak_mat_tmp308);
        const s_t weak_mat_tmp333 = gu6*weak_mat_tmp18;
        const s_t weak_mat_tmp334 = -weak_mat_tmp293 + weak_mat_tmp328*weak_mat_tmp89 + weak_mat_tmp329*weak_mat_tmp333;
        const s_t weak_mat_tmp335 = -weak_mat_tmp295 + weak_mat_tmp326*weak_mat_tmp94 + weak_mat_tmp331*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*gu5*gu6 - weak_mat_tmp188);
        const s_t weak_mat_tmp336 = -weak_mat_tmp318;
        const s_t weak_mat_tmp337 = gu7*weak_mat_tmp18;
        const s_t weak_mat_tmp338 = weak_mat_tmp151*weak_mat_tmp328 + weak_mat_tmp319 + weak_mat_tmp329*weak_mat_tmp337;
        const s_t weak_mat_tmp339 = weak_mat_tmp156*weak_mat_tmp326 + weak_mat_tmp157*weak_mat_tmp331 + weak_mat_tmp321 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp0 + weak_mat_tmp6);
        const s_t weak_mat_tmp340 = weak_mat_tmp7*(weak_mat_tmp215 + weak_mat_tmp260);
        const s_t weak_mat_tmp341 = weak_mat_tmp14*weak_mat_tmp89;
        const s_t weak_mat_tmp342 = weak_mat_tmp341*weak_mat_tmp35;
        const s_t weak_mat_tmp343 = weak_mat_tmp265 + weak_mat_tmp37;
        const s_t weak_mat_tmp344 = weak_mat_tmp267 + weak_mat_tmp41;
        const s_t weak_mat_tmp345 = weak_mat_tmp56*weak_mat_tmp94;
        const s_t weak_mat_tmp346 = weak_mat_tmp64*weak_mat_tmp94;
        const s_t weak_mat_tmp347 = weak_mat_tmp15*weak_mat_tmp333;
        const s_t weak_mat_tmp348 = weak_mat_tmp15*weak_mat_tmp89;
        const s_t weak_mat_tmp349 = weak_mat_tmp151*weak_mat_tmp347 + weak_mat_tmp337*weak_mat_tmp348;
        const s_t weak_mat_tmp350 = weak_mat_tmp56*weak_mat_tmp98;
        const s_t weak_mat_tmp351 = weak_mat_tmp156*weak_mat_tmp350 + weak_mat_tmp157*weak_mat_tmp345 + weak_mat_tmp43*(-weak_mat_tmp108 - weak_mat_tmp284);
        const s_t weak_mat_tmp352 = weak_mat_tmp165*weak_mat_tmp348 + weak_mat_tmp178*weak_mat_tmp347;
        const s_t weak_mat_tmp353 = weak_mat_tmp183*weak_mat_tmp350 + weak_mat_tmp184*weak_mat_tmp345 + weak_mat_tmp43*(-weak_mat_tmp118 - weak_mat_tmp280);
        const s_t weak_mat_tmp354 = weak_mat_tmp7*(weak_mat_tmp140 + weak_mat_tmp249);
        const s_t weak_mat_tmp355 = weak_mat_tmp14*weak_mat_tmp151;
        const s_t weak_mat_tmp356 = weak_mat_tmp35*weak_mat_tmp355;
        const s_t weak_mat_tmp357 = weak_mat_tmp192 + weak_mat_tmp300;
        const s_t weak_mat_tmp358 = weak_mat_tmp156*weak_mat_tmp56;
        const s_t weak_mat_tmp359 = weak_mat_tmp156*weak_mat_tmp64;
        const s_t weak_mat_tmp360 = weak_mat_tmp15*weak_mat_tmp151*weak_mat_tmp165 + weak_mat_tmp15*weak_mat_tmp178*weak_mat_tmp337;
        const s_t weak_mat_tmp361 = weak_mat_tmp183*weak_mat_tmp56;
        const s_t weak_mat_tmp362 = weak_mat_tmp157*weak_mat_tmp361 + weak_mat_tmp184*weak_mat_tmp358 + weak_mat_tmp43*(-weak_mat_tmp206 - weak_mat_tmp313);
        const s_t weak_mat_tmp363 = weak_mat_tmp7*(-weak_mat_tmp169 - weak_mat_tmp223);
        const s_t weak_mat_tmp364 = weak_mat_tmp14*weak_mat_tmp178;
        const s_t weak_mat_tmp365 = weak_mat_tmp35*weak_mat_tmp364;
        const s_t weak_mat_tmp366 = weak_mat_tmp183*weak_mat_tmp64;
        const s_t material0 = trial_grad0*(iso_history_qp[0] + iso_relaxation_gamma*(C01*(weak_mat_tmp43*(weak_mat_tmp39 + weak_mat_tmp42) + s_t(2)*weak_mat_tmp44*weak_mat_tmp57 + weak_mat_tmp58*weak_mat_tmp65) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp17*weak_mat_tmp19 + weak_mat_tmp20*weak_mat_tmp36)) + weak_mat_tmp3*weak_mat_tmp8) + trial_grad1*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp65 + weak_mat_tmp111) + C10*(weak_mat_tmp102*weak_mat_tmp36 + weak_mat_tmp105)) + weak_mat_tmp100*weak_mat_tmp8) + trial_grad2*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp65 + weak_mat_tmp122) + C10*(weak_mat_tmp114*weak_mat_tmp36 + weak_mat_tmp116)) + weak_mat_tmp113*weak_mat_tmp8) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp65*weak_mat_tmp75 + weak_mat_tmp84) + C10*(weak_mat_tmp36*weak_mat_tmp69 + weak_mat_tmp74)) + weak_mat_tmp67*weak_mat_tmp8) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp65 + weak_mat_tmp173) + C10*(weak_mat_tmp163*weak_mat_tmp36 + weak_mat_tmp167)) + weak_mat_tmp160*weak_mat_tmp8 + weak_mat_tmp161) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp65 + weak_mat_tmp145) + C10*(weak_mat_tmp132*weak_mat_tmp36 + weak_mat_tmp137)) + weak_mat_tmp125*weak_mat_tmp8 + weak_mat_tmp131) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp65*weak_mat_tmp91 + weak_mat_tmp99) + C10*(weak_mat_tmp36*weak_mat_tmp88 + weak_mat_tmp90)) + weak_mat_tmp8*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp65 + weak_mat_tmp159) + C10*(weak_mat_tmp150*weak_mat_tmp36 + weak_mat_tmp153)) + weak_mat_tmp147*weak_mat_tmp8 + weak_mat_tmp149) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp65 + weak_mat_tmp186) + C10*(weak_mat_tmp177*weak_mat_tmp36 + weak_mat_tmp180)) + weak_mat_tmp174*weak_mat_tmp8 + weak_mat_tmp175);
        const s_t material1 = trial_grad0*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp111 + weak_mat_tmp196*weak_mat_tmp58) + C10*(weak_mat_tmp105 + weak_mat_tmp191*weak_mat_tmp20)) + weak_mat_tmp189*weak_mat_tmp3) + trial_grad1*(iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp196 + s_t(2)*weak_mat_tmp109*weak_mat_tmp195 + weak_mat_tmp43*(weak_mat_tmp194 + weak_mat_tmp39)) + C10*(weak_mat_tmp102*weak_mat_tmp191 + s_t(4)*weak_mat_tmp103*weak_mat_tmp190 + weak_mat_tmp15)) + weak_mat_tmp100*weak_mat_tmp189) + trial_grad2*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp196 + weak_mat_tmp208) + C10*(weak_mat_tmp114*weak_mat_tmp191 + weak_mat_tmp205)) + weak_mat_tmp113*weak_mat_tmp189) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp196*weak_mat_tmp75 + weak_mat_tmp224) + C10*(weak_mat_tmp191*weak_mat_tmp69 + weak_mat_tmp222)) + weak_mat_tmp189*weak_mat_tmp67 + weak_mat_tmp221) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp196 + weak_mat_tmp211) + C10*(weak_mat_tmp163*weak_mat_tmp191 + weak_mat_tmp209)) + weak_mat_tmp160*weak_mat_tmp189) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp196 + weak_mat_tmp217) + C10*(weak_mat_tmp132*weak_mat_tmp191 + weak_mat_tmp214)) + weak_mat_tmp125*weak_mat_tmp189 + weak_mat_tmp212) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp196*weak_mat_tmp91 + weak_mat_tmp220) + C10*(weak_mat_tmp191*weak_mat_tmp88 + weak_mat_tmp218)) + weak_mat_tmp148 + weak_mat_tmp189*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp196 + weak_mat_tmp203) + C10*(weak_mat_tmp150*weak_mat_tmp191 + weak_mat_tmp200)) + weak_mat_tmp147*weak_mat_tmp189) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp196 + weak_mat_tmp231) + C10*(weak_mat_tmp177*weak_mat_tmp191 + weak_mat_tmp228)) + weak_mat_tmp174*weak_mat_tmp189 + weak_mat_tmp226);
        const s_t material2 = trial_grad0*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp122 + weak_mat_tmp238*weak_mat_tmp58) + C10*(weak_mat_tmp116 + weak_mat_tmp20*weak_mat_tmp236)) + weak_mat_tmp234*weak_mat_tmp3) + trial_grad1*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp238 + weak_mat_tmp208) + C10*(weak_mat_tmp102*weak_mat_tmp236 + weak_mat_tmp205)) + weak_mat_tmp100*weak_mat_tmp234) + trial_grad2*(iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp238 + s_t(2)*weak_mat_tmp120*weak_mat_tmp237 + weak_mat_tmp43*(weak_mat_tmp194 + weak_mat_tmp42)) + C10*(weak_mat_tmp114*weak_mat_tmp236 + weak_mat_tmp15 + s_t(4)*weak_mat_tmp204*weak_mat_tmp235)) + weak_mat_tmp113*weak_mat_tmp234) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp238*weak_mat_tmp75 + weak_mat_tmp250) + C10*(weak_mat_tmp236*weak_mat_tmp69 + weak_mat_tmp248)) + weak_mat_tmp130 + weak_mat_tmp234*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp238 + weak_mat_tmp261) + C10*(weak_mat_tmp163*weak_mat_tmp236 + weak_mat_tmp259)) + weak_mat_tmp160*weak_mat_tmp234 + weak_mat_tmp258) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp238 + weak_mat_tmp244) + C10*(weak_mat_tmp132*weak_mat_tmp236 + weak_mat_tmp242)) + weak_mat_tmp125*weak_mat_tmp234) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp238*weak_mat_tmp91 + weak_mat_tmp257) + C10*(weak_mat_tmp236*weak_mat_tmp88 + weak_mat_tmp255)) + weak_mat_tmp234*weak_mat_tmp87 + weak_mat_tmp254) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp238 + weak_mat_tmp253) + C10*(weak_mat_tmp150*weak_mat_tmp236 + weak_mat_tmp251)) + weak_mat_tmp147*weak_mat_tmp234 + weak_mat_tmp225) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp238 + weak_mat_tmp246) + C10*(weak_mat_tmp177*weak_mat_tmp236 + weak_mat_tmp245)) + weak_mat_tmp174*weak_mat_tmp234);
        const s_t material3 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp270*weak_mat_tmp58 + weak_mat_tmp84) + C10*(weak_mat_tmp20*weak_mat_tmp264 + weak_mat_tmp74)) + weak_mat_tmp262*weak_mat_tmp3) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp270 + weak_mat_tmp224) + C10*(weak_mat_tmp102*weak_mat_tmp264 + weak_mat_tmp222)) + weak_mat_tmp100*weak_mat_tmp262 + weak_mat_tmp221) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp270 + weak_mat_tmp250) + C10*(weak_mat_tmp114*weak_mat_tmp264 + weak_mat_tmp248)) + weak_mat_tmp113*weak_mat_tmp262 + weak_mat_tmp130) + trial_grad3*(iso_history_qp[0] + iso_relaxation_gamma*(C01*(s_t(2)*weak_mat_tmp269*weak_mat_tmp82 + weak_mat_tmp270*weak_mat_tmp75 + weak_mat_tmp43*(weak_mat_tmp266 + weak_mat_tmp268)) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp247*weak_mat_tmp263 + weak_mat_tmp264*weak_mat_tmp69)) + weak_mat_tmp262*weak_mat_tmp67) + trial_grad4*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp270 + weak_mat_tmp285) + C10*(weak_mat_tmp163*weak_mat_tmp264 + weak_mat_tmp283)) + weak_mat_tmp160*weak_mat_tmp262) + trial_grad5*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp270 + weak_mat_tmp281) + C10*(weak_mat_tmp132*weak_mat_tmp264 + weak_mat_tmp279)) + weak_mat_tmp125*weak_mat_tmp262) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp270*weak_mat_tmp91 + weak_mat_tmp278) + C10*(weak_mat_tmp264*weak_mat_tmp88 + weak_mat_tmp274)) + weak_mat_tmp262*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp270 + weak_mat_tmp290) + C10*(weak_mat_tmp150*weak_mat_tmp264 + weak_mat_tmp288)) + weak_mat_tmp147*weak_mat_tmp262 + weak_mat_tmp286) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp270 + weak_mat_tmp296) + C10*(weak_mat_tmp177*weak_mat_tmp264 + weak_mat_tmp294)) + weak_mat_tmp174*weak_mat_tmp262 + weak_mat_tmp292);
        const s_t material4 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp173 + weak_mat_tmp303*weak_mat_tmp58) + C10*(weak_mat_tmp167 + weak_mat_tmp20*weak_mat_tmp299)) + weak_mat_tmp161 + weak_mat_tmp297*weak_mat_tmp3) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp303 + weak_mat_tmp211) + C10*(weak_mat_tmp102*weak_mat_tmp299 + weak_mat_tmp209)) + weak_mat_tmp100*weak_mat_tmp297) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp303 + weak_mat_tmp261) + C10*(weak_mat_tmp114*weak_mat_tmp299 + weak_mat_tmp259)) + weak_mat_tmp113*weak_mat_tmp297 + weak_mat_tmp258) + trial_grad3*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp285 + weak_mat_tmp303*weak_mat_tmp75) + C10*(weak_mat_tmp283 + weak_mat_tmp299*weak_mat_tmp69)) + weak_mat_tmp297*weak_mat_tmp67) + trial_grad4*(iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp303 + s_t(2)*weak_mat_tmp170*weak_mat_tmp302 + weak_mat_tmp43*(weak_mat_tmp266 + weak_mat_tmp301)) + C10*(weak_mat_tmp15 + weak_mat_tmp163*weak_mat_tmp299 + s_t(4)*weak_mat_tmp282*weak_mat_tmp298)) + weak_mat_tmp160*weak_mat_tmp297) + trial_grad5*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp303 + weak_mat_tmp314) + C10*(weak_mat_tmp132*weak_mat_tmp299 + weak_mat_tmp312)) + weak_mat_tmp125*weak_mat_tmp297) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp303*weak_mat_tmp91 + weak_mat_tmp317) + C10*(weak_mat_tmp299*weak_mat_tmp88 + weak_mat_tmp316)) + weak_mat_tmp297*weak_mat_tmp87 + weak_mat_tmp315) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp303 + weak_mat_tmp310) + C10*(weak_mat_tmp150*weak_mat_tmp299 + weak_mat_tmp307)) + weak_mat_tmp147*weak_mat_tmp297) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp303 + weak_mat_tmp322) + C10*(weak_mat_tmp177*weak_mat_tmp299 + weak_mat_tmp320)) + weak_mat_tmp174*weak_mat_tmp297 + weak_mat_tmp318);
        const s_t material5 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp145 + weak_mat_tmp327*weak_mat_tmp58) + C10*(weak_mat_tmp137 + weak_mat_tmp20*weak_mat_tmp325)) + weak_mat_tmp131 + weak_mat_tmp3*weak_mat_tmp323) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp327 + weak_mat_tmp217) + C10*(weak_mat_tmp102*weak_mat_tmp325 + weak_mat_tmp214)) + weak_mat_tmp100*weak_mat_tmp323 + weak_mat_tmp212) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp327 + weak_mat_tmp244) + C10*(weak_mat_tmp114*weak_mat_tmp325 + weak_mat_tmp242)) + weak_mat_tmp113*weak_mat_tmp323) + trial_grad3*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp281 + weak_mat_tmp327*weak_mat_tmp75) + C10*(weak_mat_tmp279 + weak_mat_tmp325*weak_mat_tmp69)) + weak_mat_tmp323*weak_mat_tmp67) + trial_grad4*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp327 + weak_mat_tmp314) + C10*(weak_mat_tmp163*weak_mat_tmp325 + weak_mat_tmp312)) + weak_mat_tmp160*weak_mat_tmp323) + trial_grad5*(iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp327 + s_t(2)*weak_mat_tmp141*weak_mat_tmp326 + weak_mat_tmp43*(weak_mat_tmp268 + weak_mat_tmp301)) + C10*(weak_mat_tmp132*weak_mat_tmp325 + weak_mat_tmp15 + s_t(4)*weak_mat_tmp311*weak_mat_tmp324)) + weak_mat_tmp125*weak_mat_tmp323) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp327*weak_mat_tmp91 + weak_mat_tmp335) + C10*(weak_mat_tmp325*weak_mat_tmp88 + weak_mat_tmp334)) + weak_mat_tmp291 + weak_mat_tmp323*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp327 + weak_mat_tmp339) + C10*(weak_mat_tmp150*weak_mat_tmp325 + weak_mat_tmp338)) + weak_mat_tmp147*weak_mat_tmp323 + weak_mat_tmp336) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp327 + weak_mat_tmp332) + C10*(weak_mat_tmp177*weak_mat_tmp325 + weak_mat_tmp330)) + weak_mat_tmp174*weak_mat_tmp323);
        const s_t material6 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp346*weak_mat_tmp58 + weak_mat_tmp99) + C10*(weak_mat_tmp20*weak_mat_tmp342 + weak_mat_tmp90)) + weak_mat_tmp3*weak_mat_tmp340) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp346 + weak_mat_tmp220) + C10*(weak_mat_tmp102*weak_mat_tmp342 + weak_mat_tmp218)) + weak_mat_tmp100*weak_mat_tmp340 + weak_mat_tmp148) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp346 + weak_mat_tmp257) + C10*(weak_mat_tmp114*weak_mat_tmp342 + weak_mat_tmp255)) + weak_mat_tmp113*weak_mat_tmp340 + weak_mat_tmp254) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp278 + weak_mat_tmp346*weak_mat_tmp75) + C10*(weak_mat_tmp274 + weak_mat_tmp342*weak_mat_tmp69)) + weak_mat_tmp340*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp346 + weak_mat_tmp317) + C10*(weak_mat_tmp163*weak_mat_tmp342 + weak_mat_tmp316)) + weak_mat_tmp160*weak_mat_tmp340 + weak_mat_tmp315) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp346 + weak_mat_tmp335) + C10*(weak_mat_tmp132*weak_mat_tmp342 + weak_mat_tmp334)) + weak_mat_tmp125*weak_mat_tmp340 + weak_mat_tmp291) + trial_grad6*(iso_history_qp[0] + iso_relaxation_gamma*(C01*(s_t(2)*weak_mat_tmp345*weak_mat_tmp98 + weak_mat_tmp346*weak_mat_tmp91 + weak_mat_tmp43*(weak_mat_tmp343 + weak_mat_tmp344)) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp333*weak_mat_tmp341 + weak_mat_tmp342*weak_mat_tmp88)) + weak_mat_tmp340*weak_mat_tmp87) + trial_grad7*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp346 + weak_mat_tmp351) + C10*(weak_mat_tmp150*weak_mat_tmp342 + weak_mat_tmp349)) + weak_mat_tmp147*weak_mat_tmp340) + trial_grad8*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp346 + weak_mat_tmp353) + C10*(weak_mat_tmp177*weak_mat_tmp342 + weak_mat_tmp352)) + weak_mat_tmp174*weak_mat_tmp340);
        const s_t material7 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp159 + weak_mat_tmp359*weak_mat_tmp58) + C10*(weak_mat_tmp153 + weak_mat_tmp20*weak_mat_tmp356)) + weak_mat_tmp149 + weak_mat_tmp3*weak_mat_tmp354) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp359 + weak_mat_tmp203) + C10*(weak_mat_tmp102*weak_mat_tmp356 + weak_mat_tmp200)) + weak_mat_tmp100*weak_mat_tmp354) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp359 + weak_mat_tmp253) + C10*(weak_mat_tmp114*weak_mat_tmp356 + weak_mat_tmp251)) + weak_mat_tmp113*weak_mat_tmp354 + weak_mat_tmp225) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp290 + weak_mat_tmp359*weak_mat_tmp75) + C10*(weak_mat_tmp288 + weak_mat_tmp356*weak_mat_tmp69)) + weak_mat_tmp286 + weak_mat_tmp354*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp359 + weak_mat_tmp310) + C10*(weak_mat_tmp163*weak_mat_tmp356 + weak_mat_tmp307)) + weak_mat_tmp160*weak_mat_tmp354) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp359 + weak_mat_tmp339) + C10*(weak_mat_tmp132*weak_mat_tmp356 + weak_mat_tmp338)) + weak_mat_tmp125*weak_mat_tmp354 + weak_mat_tmp336) + trial_grad6*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp351 + weak_mat_tmp359*weak_mat_tmp91) + C10*(weak_mat_tmp349 + weak_mat_tmp356*weak_mat_tmp88)) + weak_mat_tmp354*weak_mat_tmp87) + trial_grad7*(iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp359 + s_t(2)*weak_mat_tmp157*weak_mat_tmp358 + weak_mat_tmp43*(weak_mat_tmp343 + weak_mat_tmp357)) + C10*(weak_mat_tmp15 + weak_mat_tmp150*weak_mat_tmp356 + s_t(4)*weak_mat_tmp337*weak_mat_tmp355)) + weak_mat_tmp147*weak_mat_tmp354) + trial_grad8*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp359 + weak_mat_tmp362) + C10*(weak_mat_tmp177*weak_mat_tmp356 + weak_mat_tmp360)) + weak_mat_tmp174*weak_mat_tmp354);
        const s_t material8 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp186 + weak_mat_tmp366*weak_mat_tmp58) + C10*(weak_mat_tmp180 + weak_mat_tmp20*weak_mat_tmp365)) + weak_mat_tmp175 + weak_mat_tmp3*weak_mat_tmp363) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp366 + weak_mat_tmp231) + C10*(weak_mat_tmp102*weak_mat_tmp365 + weak_mat_tmp228)) + weak_mat_tmp100*weak_mat_tmp363 + weak_mat_tmp226) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp366 + weak_mat_tmp246) + C10*(weak_mat_tmp114*weak_mat_tmp365 + weak_mat_tmp245)) + weak_mat_tmp113*weak_mat_tmp363) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp296 + weak_mat_tmp366*weak_mat_tmp75) + C10*(weak_mat_tmp294 + weak_mat_tmp365*weak_mat_tmp69)) + weak_mat_tmp292 + weak_mat_tmp363*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp366 + weak_mat_tmp322) + C10*(weak_mat_tmp163*weak_mat_tmp365 + weak_mat_tmp320)) + weak_mat_tmp160*weak_mat_tmp363 + weak_mat_tmp318) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp366 + weak_mat_tmp332) + C10*(weak_mat_tmp132*weak_mat_tmp365 + weak_mat_tmp330)) + weak_mat_tmp125*weak_mat_tmp363) + trial_grad6*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp353 + weak_mat_tmp366*weak_mat_tmp91) + C10*(weak_mat_tmp352 + weak_mat_tmp365*weak_mat_tmp88)) + weak_mat_tmp363*weak_mat_tmp87) + trial_grad7*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp366 + weak_mat_tmp362) + C10*(weak_mat_tmp150*weak_mat_tmp365 + weak_mat_tmp360)) + weak_mat_tmp147*weak_mat_tmp363) + trial_grad8*(iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp366 + s_t(2)*weak_mat_tmp184*weak_mat_tmp361 + weak_mat_tmp43*(weak_mat_tmp344 + weak_mat_tmp357)) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp165*weak_mat_tmp364 + weak_mat_tmp177*weak_mat_tmp365)) + weak_mat_tmp174*weak_mat_tmp363);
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

extern "C" int mooney_rivlin_prony_tet4_apply_packed_i_msoa_team(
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
    const real_t C01,
    const real_t C10,
    const real_t K,
    const real_t iso_relaxation_gamma,
    const void *const RSTR iso_history,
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
        return mooney_rivlin_prony_tet4_apply_packed_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return mooney_rivlin_prony_tet4_apply_packed_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_apply_packed_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int mooney_rivlin_prony_tet4_apply_packed_i_msoa(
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
    const real_t C01,
    const real_t C10,
    const real_t K,
    const real_t iso_relaxation_gamma,
    const void *const RSTR iso_history,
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
      return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_apply_packed_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = mooney_rivlin_prony_tet4_apply_packed_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, points, C01, C10, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

template <typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa_impl(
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
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
        const ptrdiff_t qp_stride = nelements;
        s_t bout_data[NS * NC][LANES];
        {
          const s_t qw = (s_t(1) / s_t(6));
          const s_t *const RSTR iso_history_q = iso_history + evb;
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
          const s_t iso_history_qp[6] = {iso_history_q[lane], iso_history_q[1 * qp_stride + lane], iso_history_q[2 * qp_stride + lane], iso_history_q[3 * qp_stride + lane], iso_history_q[4 * qp_stride + lane], iso_history_q[5 * qp_stride + lane]};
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
        const s_t weak_mat_tmp3 = -weak_mat_tmp0 + weak_mat_tmp1*weak_mat_tmp2;
        const s_t weak_mat_tmp4 = s_t(2)*weak_mat_tmp0;
        const s_t weak_mat_tmp5 = weak_mat_tmp1*weak_mat_tmp2;
        const s_t weak_mat_tmp6 = -s_t(2)*weak_mat_tmp5;
        const s_t weak_mat_tmp7 = ((s_t(1) / s_t(2)))*K;
        const s_t weak_mat_tmp8 = weak_mat_tmp7*(-weak_mat_tmp4 - weak_mat_tmp6);
        const s_t weak_mat_tmp9 = gu3*weak_mat_tmp2;
        const s_t weak_mat_tmp10 = gu6*weak_mat_tmp1;
        const s_t weak_mat_tmp11 = gu0 + s_t(1);
        const s_t weak_mat_tmp12 = gu1*gu5*gu6 - gu1*weak_mat_tmp9 + gu2*gu3*gu7 - gu2*weak_mat_tmp10 - weak_mat_tmp0*weak_mat_tmp11 + weak_mat_tmp1*weak_mat_tmp11*weak_mat_tmp2;
        const s_t weak_mat_tmp13 = sfem_rcbrt(weak_mat_tmp12);
        const s_t weak_mat_tmp14 = pow_2(weak_mat_tmp13);
        const s_t weak_mat_tmp15 = s_t(2)*weak_mat_tmp14;
        const s_t weak_mat_tmp16 = ((s_t(2) / s_t(3)))*weak_mat_tmp0 - (s_t(2) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp17 = weak_mat_tmp14*weak_mat_tmp16;
        const s_t weak_mat_tmp18 = pow_m1(weak_mat_tmp12);
        const s_t weak_mat_tmp19 = weak_mat_tmp11*weak_mat_tmp18;
        const s_t weak_mat_tmp20 = ((s_t(5) / s_t(3)))*weak_mat_tmp0 - (s_t(5) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp21 = pow_2(gu3);
        const s_t weak_mat_tmp22 = pow_2(gu6);
        const s_t weak_mat_tmp23 = pow_2(weak_mat_tmp11);
        const s_t weak_mat_tmp24 = weak_mat_tmp21 + weak_mat_tmp22 + weak_mat_tmp23;
        const s_t weak_mat_tmp25 = pow_2(gu1);
        const s_t weak_mat_tmp26 = pow_2(gu7);
        const s_t weak_mat_tmp27 = pow_2(weak_mat_tmp1);
        const s_t weak_mat_tmp28 = weak_mat_tmp25 + weak_mat_tmp26 + weak_mat_tmp27;
        const s_t weak_mat_tmp29 = pow_2(gu2);
        const s_t weak_mat_tmp30 = pow_2(gu5);
        const s_t weak_mat_tmp31 = pow_2(weak_mat_tmp2);
        const s_t weak_mat_tmp32 = weak_mat_tmp29 + weak_mat_tmp30 + weak_mat_tmp31;
        const s_t weak_mat_tmp33 = weak_mat_tmp24 + weak_mat_tmp28 + weak_mat_tmp32;
        const s_t weak_mat_tmp34 = pow_m2(weak_mat_tmp12);
        const s_t weak_mat_tmp35 = weak_mat_tmp33*weak_mat_tmp34;
        const s_t weak_mat_tmp36 = weak_mat_tmp17*weak_mat_tmp35;
        const s_t weak_mat_tmp37 = s_t(2)*weak_mat_tmp30;
        const s_t weak_mat_tmp38 = s_t(2)*weak_mat_tmp31;
        const s_t weak_mat_tmp39 = weak_mat_tmp37 + weak_mat_tmp38;
        const s_t weak_mat_tmp40 = s_t(2)*weak_mat_tmp26;
        const s_t weak_mat_tmp41 = s_t(2)*weak_mat_tmp27;
        const s_t weak_mat_tmp42 = weak_mat_tmp40 + weak_mat_tmp41;
        const s_t weak_mat_tmp43 = weak_mat_tmp13*weak_mat_tmp18;
        const s_t weak_mat_tmp44 = ((s_t(4) / s_t(3)))*weak_mat_tmp0 - (s_t(4) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp45 = gu6*gu7;
        const s_t weak_mat_tmp46 = gu1*weak_mat_tmp11;
        const s_t weak_mat_tmp47 = gu3*weak_mat_tmp1;
        const s_t weak_mat_tmp48 = weak_mat_tmp45 + weak_mat_tmp46 + weak_mat_tmp47;
        const s_t weak_mat_tmp49 = s_t(2)*gu1;
        const s_t weak_mat_tmp50 = gu3*gu5;
        const s_t weak_mat_tmp51 = gu2*weak_mat_tmp11;
        const s_t weak_mat_tmp52 = gu6*weak_mat_tmp2;
        const s_t weak_mat_tmp53 = weak_mat_tmp50 + weak_mat_tmp51 + weak_mat_tmp52;
        const s_t weak_mat_tmp54 = s_t(2)*gu2;
        const s_t weak_mat_tmp55 = s_t(2)*weak_mat_tmp11;
        const s_t weak_mat_tmp56 = weak_mat_tmp13*weak_mat_tmp34;
        const s_t weak_mat_tmp57 = weak_mat_tmp56*(s_t(2)*weak_mat_tmp11*weak_mat_tmp33 - weak_mat_tmp24*weak_mat_tmp55 - weak_mat_tmp48*weak_mat_tmp49 - weak_mat_tmp53*weak_mat_tmp54);
        const s_t weak_mat_tmp58 = ((s_t(7) / s_t(3)))*weak_mat_tmp0 - (s_t(7) / s_t(3))*weak_mat_tmp5;
        const s_t weak_mat_tmp59 = gu1*gu2;
        const s_t weak_mat_tmp60 = gu5*weak_mat_tmp1;
        const s_t weak_mat_tmp61 = gu7*weak_mat_tmp2;
        const s_t weak_mat_tmp62 = weak_mat_tmp59 + weak_mat_tmp60 + weak_mat_tmp61;
        const s_t weak_mat_tmp63 = -(s_t(1) / s_t(2))*pow_2(weak_mat_tmp24) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp28) - (s_t(1) / s_t(2))*pow_2(weak_mat_tmp32) + ((s_t(1) / s_t(2)))*pow_2(weak_mat_tmp33) - pow_2(weak_mat_tmp48) - pow_2(weak_mat_tmp53) - pow_2(weak_mat_tmp62);
        const s_t weak_mat_tmp64 = weak_mat_tmp13*weak_mat_tmp63/pow_3(weak_mat_tmp12);
        const s_t weak_mat_tmp65 = weak_mat_tmp44*weak_mat_tmp64;
        const s_t weak_mat_tmp66 = gu1*weak_mat_tmp2;
        const s_t weak_mat_tmp67 = gu2*gu7 - weak_mat_tmp66;
        const s_t weak_mat_tmp68 = gu2*gu7;
        const s_t weak_mat_tmp69 = ((s_t(5) / s_t(3)))*weak_mat_tmp66 - (s_t(5) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp70 = weak_mat_tmp15*weak_mat_tmp16;
        const s_t weak_mat_tmp71 = weak_mat_tmp18*weak_mat_tmp70;
        const s_t weak_mat_tmp72 = ((s_t(2) / s_t(3)))*weak_mat_tmp66 - (s_t(2) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp73 = weak_mat_tmp15*weak_mat_tmp19;
        const s_t weak_mat_tmp74 = gu3*weak_mat_tmp71 + weak_mat_tmp72*weak_mat_tmp73;
        const s_t weak_mat_tmp75 = ((s_t(7) / s_t(3)))*weak_mat_tmp66 - (s_t(7) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp76 = gu5*weak_mat_tmp54;
        const s_t weak_mat_tmp77 = weak_mat_tmp1*weak_mat_tmp49;
        const s_t weak_mat_tmp78 = ((s_t(4) / s_t(3)))*weak_mat_tmp66 - (s_t(4) / s_t(3))*weak_mat_tmp68;
        const s_t weak_mat_tmp79 = s_t(2)*gu3;
        const s_t weak_mat_tmp80 = s_t(2)*gu5;
        const s_t weak_mat_tmp81 = s_t(2)*weak_mat_tmp1;
        const s_t weak_mat_tmp82 = s_t(2)*gu3*weak_mat_tmp33 - weak_mat_tmp24*weak_mat_tmp79 - weak_mat_tmp48*weak_mat_tmp81 - weak_mat_tmp53*weak_mat_tmp80;
        const s_t weak_mat_tmp83 = weak_mat_tmp44*weak_mat_tmp56;
        const s_t weak_mat_tmp84 = weak_mat_tmp43*(-weak_mat_tmp76 - weak_mat_tmp77) + weak_mat_tmp57*weak_mat_tmp78 + weak_mat_tmp82*weak_mat_tmp83;
        const s_t weak_mat_tmp85 = gu1*gu5;
        const s_t weak_mat_tmp86 = gu2*weak_mat_tmp1;
        const s_t weak_mat_tmp87 = weak_mat_tmp85 - weak_mat_tmp86;
        const s_t weak_mat_tmp88 = ((s_t(5) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp89 = ((s_t(2) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp90 = gu6*weak_mat_tmp71 + weak_mat_tmp73*weak_mat_tmp89;
        const s_t weak_mat_tmp91 = ((s_t(7) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp92 = gu7*weak_mat_tmp49;
        const s_t weak_mat_tmp93 = weak_mat_tmp2*weak_mat_tmp54;
        const s_t weak_mat_tmp94 = ((s_t(4) / s_t(3)))*gu2*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp85;
        const s_t weak_mat_tmp95 = s_t(2)*gu6;
        const s_t weak_mat_tmp96 = s_t(2)*gu7;
        const s_t weak_mat_tmp97 = s_t(2)*weak_mat_tmp2;
        const s_t weak_mat_tmp98 = s_t(2)*gu6*weak_mat_tmp33 - weak_mat_tmp24*weak_mat_tmp95 - weak_mat_tmp48*weak_mat_tmp96 - weak_mat_tmp53*weak_mat_tmp97;
        const s_t weak_mat_tmp99 = weak_mat_tmp43*(-weak_mat_tmp92 - weak_mat_tmp93) + weak_mat_tmp57*weak_mat_tmp94 + weak_mat_tmp83*weak_mat_tmp98;
        const s_t weak_mat_tmp100 = gu5*gu6 - weak_mat_tmp9;
        const s_t weak_mat_tmp101 = gu5*gu6;
        const s_t weak_mat_tmp102 = -(s_t(5) / s_t(3))*weak_mat_tmp101 + ((s_t(5) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp103 = gu1*weak_mat_tmp18;
        const s_t weak_mat_tmp104 = -(s_t(2) / s_t(3))*weak_mat_tmp101 + ((s_t(2) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp105 = weak_mat_tmp103*weak_mat_tmp70 + weak_mat_tmp104*weak_mat_tmp73;
        const s_t weak_mat_tmp106 = -(s_t(7) / s_t(3))*weak_mat_tmp101 + ((s_t(7) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp107 = s_t(2)*weak_mat_tmp45;
        const s_t weak_mat_tmp108 = s_t(2)*weak_mat_tmp47;
        const s_t weak_mat_tmp109 = -(s_t(4) / s_t(3))*weak_mat_tmp101 + ((s_t(4) / s_t(3)))*weak_mat_tmp9;
        const s_t weak_mat_tmp110 = s_t(2)*gu1*weak_mat_tmp33 - weak_mat_tmp28*weak_mat_tmp49 - weak_mat_tmp48*weak_mat_tmp55 - weak_mat_tmp54*weak_mat_tmp62;
        const s_t weak_mat_tmp111 = weak_mat_tmp109*weak_mat_tmp57 + weak_mat_tmp110*weak_mat_tmp83 + weak_mat_tmp43*(-weak_mat_tmp107 - weak_mat_tmp108);
        const s_t weak_mat_tmp112 = gu3*gu7;
        const s_t weak_mat_tmp113 = -weak_mat_tmp10 + weak_mat_tmp112;
        const s_t weak_mat_tmp114 = ((s_t(5) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(5) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp115 = ((s_t(2) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(2) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp116 = gu2*weak_mat_tmp71 + weak_mat_tmp115*weak_mat_tmp73;
        const s_t weak_mat_tmp117 = ((s_t(7) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(7) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp118 = s_t(2)*weak_mat_tmp50;
        const s_t weak_mat_tmp119 = s_t(2)*weak_mat_tmp52;
        const s_t weak_mat_tmp120 = ((s_t(4) / s_t(3)))*gu6*weak_mat_tmp1 - (s_t(4) / s_t(3))*weak_mat_tmp112;
        const s_t weak_mat_tmp121 = s_t(2)*gu2*weak_mat_tmp33 - weak_mat_tmp32*weak_mat_tmp54 - weak_mat_tmp49*weak_mat_tmp62 - weak_mat_tmp53*weak_mat_tmp55;
        const s_t weak_mat_tmp122 = weak_mat_tmp120*weak_mat_tmp57 + weak_mat_tmp121*weak_mat_tmp83 + weak_mat_tmp43*(-weak_mat_tmp118 - weak_mat_tmp119);
        const s_t weak_mat_tmp123 = gu1*gu6;
        const s_t weak_mat_tmp124 = gu7*weak_mat_tmp11;
        const s_t weak_mat_tmp125 = weak_mat_tmp123 - weak_mat_tmp124;
        const s_t weak_mat_tmp126 = gu0*gu4;
        const s_t weak_mat_tmp127 = gu1*gu3;
        const s_t weak_mat_tmp128 = gu2*gu6;
        const s_t weak_mat_tmp129 = K*(gu0*gu8 - gu0*weak_mat_tmp0 + gu0 + gu1*weak_mat_tmp101 + gu2*weak_mat_tmp112 + gu4*gu8 - gu4*weak_mat_tmp128 + gu4 + gu8*weak_mat_tmp126 - gu8*weak_mat_tmp127 + gu8 - weak_mat_tmp0 + weak_mat_tmp126 - weak_mat_tmp127 - weak_mat_tmp128);
        const s_t weak_mat_tmp130 = gu7*weak_mat_tmp129;
        const s_t weak_mat_tmp131 = -weak_mat_tmp130;
        const s_t weak_mat_tmp132 = ((s_t(5) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(5) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp133 = ((s_t(2) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(2) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp134 = ((s_t(2) / s_t(3)))*weak_mat_tmp14*weak_mat_tmp33;
        const s_t weak_mat_tmp135 = weak_mat_tmp134*weak_mat_tmp18;
        const s_t weak_mat_tmp136 = gu7*weak_mat_tmp135;
        const s_t weak_mat_tmp137 = gu5*weak_mat_tmp71 + weak_mat_tmp133*weak_mat_tmp73 + weak_mat_tmp136;
        const s_t weak_mat_tmp138 = ((s_t(7) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(7) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp139 = gu2*gu3;
        const s_t weak_mat_tmp140 = s_t(2)*weak_mat_tmp139;
        const s_t weak_mat_tmp141 = ((s_t(4) / s_t(3)))*gu7*weak_mat_tmp11 - (s_t(4) / s_t(3))*weak_mat_tmp123;
        const s_t weak_mat_tmp142 = s_t(2)*gu5*weak_mat_tmp33 - weak_mat_tmp32*weak_mat_tmp80 - weak_mat_tmp53*weak_mat_tmp79 - weak_mat_tmp62*weak_mat_tmp81;
        const s_t weak_mat_tmp143 = ((s_t(4) / s_t(3)))*weak_mat_tmp56*weak_mat_tmp63;
        const s_t weak_mat_tmp144 = gu7*weak_mat_tmp143;
        const s_t weak_mat_tmp145 = weak_mat_tmp141*weak_mat_tmp57 + weak_mat_tmp142*weak_mat_tmp83 + weak_mat_tmp144 + weak_mat_tmp43*(s_t(4)*gu5*weak_mat_tmp11 - weak_mat_tmp140);
        const s_t weak_mat_tmp146 = gu5*weak_mat_tmp11;
        const s_t weak_mat_tmp147 = weak_mat_tmp139 - weak_mat_tmp146;
        const s_t weak_mat_tmp148 = gu5*weak_mat_tmp129;
        const s_t weak_mat_tmp149 = -weak_mat_tmp148;
        const s_t weak_mat_tmp150 = ((s_t(5) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(5) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp151 = ((s_t(2) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(2) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp152 = gu5*weak_mat_tmp135;
        const s_t weak_mat_tmp153 = gu7*weak_mat_tmp71 + weak_mat_tmp151*weak_mat_tmp73 + weak_mat_tmp152;
        const s_t weak_mat_tmp154 = ((s_t(7) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(7) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp155 = s_t(2)*weak_mat_tmp123;
        const s_t weak_mat_tmp156 = ((s_t(4) / s_t(3)))*gu5*weak_mat_tmp11 - (s_t(4) / s_t(3))*weak_mat_tmp139;
        const s_t weak_mat_tmp157 = s_t(2)*gu7*weak_mat_tmp33 - weak_mat_tmp28*weak_mat_tmp96 - weak_mat_tmp48*weak_mat_tmp95 - weak_mat_tmp62*weak_mat_tmp97;
        const s_t weak_mat_tmp158 = gu5*weak_mat_tmp143;
        const s_t weak_mat_tmp159 = weak_mat_tmp156*weak_mat_tmp57 + weak_mat_tmp157*weak_mat_tmp83 + weak_mat_tmp158 + weak_mat_tmp43*(s_t(4)*gu7*weak_mat_tmp11 - weak_mat_tmp155);
        const s_t weak_mat_tmp160 = weak_mat_tmp11*weak_mat_tmp2 - weak_mat_tmp128;
        const s_t weak_mat_tmp161 = weak_mat_tmp129*weak_mat_tmp2;
        const s_t weak_mat_tmp162 = weak_mat_tmp11*weak_mat_tmp2;
        const s_t weak_mat_tmp163 = ((s_t(5) / s_t(3)))*weak_mat_tmp128 - (s_t(5) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp164 = ((s_t(2) / s_t(3)))*weak_mat_tmp128 - (s_t(2) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp165 = weak_mat_tmp18*weak_mat_tmp2;
        const s_t weak_mat_tmp166 = weak_mat_tmp134*weak_mat_tmp165;
        const s_t weak_mat_tmp167 = weak_mat_tmp1*weak_mat_tmp71 + weak_mat_tmp164*weak_mat_tmp73 - weak_mat_tmp166;
        const s_t weak_mat_tmp168 = ((s_t(7) / s_t(3)))*weak_mat_tmp128 - (s_t(7) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp169 = s_t(2)*weak_mat_tmp127;
        const s_t weak_mat_tmp170 = ((s_t(4) / s_t(3)))*weak_mat_tmp128 - (s_t(4) / s_t(3))*weak_mat_tmp162;
        const s_t weak_mat_tmp171 = s_t(2)*weak_mat_tmp1*weak_mat_tmp33 - weak_mat_tmp28*weak_mat_tmp81 - weak_mat_tmp48*weak_mat_tmp79 - weak_mat_tmp62*weak_mat_tmp80;
        const s_t weak_mat_tmp172 = weak_mat_tmp143*weak_mat_tmp2;
        const s_t weak_mat_tmp173 = weak_mat_tmp170*weak_mat_tmp57 + weak_mat_tmp171*weak_mat_tmp83 - weak_mat_tmp172 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp1*weak_mat_tmp11 - weak_mat_tmp169);
        const s_t weak_mat_tmp174 = weak_mat_tmp1*weak_mat_tmp11 - weak_mat_tmp127;
        const s_t weak_mat_tmp175 = weak_mat_tmp1*weak_mat_tmp129;
        const s_t weak_mat_tmp176 = weak_mat_tmp1*weak_mat_tmp11;
        const s_t weak_mat_tmp177 = ((s_t(5) / s_t(3)))*weak_mat_tmp127 - (s_t(5) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp178 = ((s_t(2) / s_t(3)))*weak_mat_tmp127 - (s_t(2) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp179 = weak_mat_tmp1*weak_mat_tmp135;
        const s_t weak_mat_tmp180 = weak_mat_tmp178*weak_mat_tmp73 - weak_mat_tmp179 + weak_mat_tmp2*weak_mat_tmp71;
        const s_t weak_mat_tmp181 = ((s_t(7) / s_t(3)))*weak_mat_tmp127 - (s_t(7) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp182 = s_t(2)*weak_mat_tmp128;
        const s_t weak_mat_tmp183 = ((s_t(4) / s_t(3)))*weak_mat_tmp127 - (s_t(4) / s_t(3))*weak_mat_tmp176;
        const s_t weak_mat_tmp184 = s_t(2)*weak_mat_tmp2*weak_mat_tmp33 - weak_mat_tmp32*weak_mat_tmp97 - weak_mat_tmp53*weak_mat_tmp95 - weak_mat_tmp62*weak_mat_tmp96;
        const s_t weak_mat_tmp185 = weak_mat_tmp1*weak_mat_tmp143;
        const s_t weak_mat_tmp186 = weak_mat_tmp183*weak_mat_tmp57 + weak_mat_tmp184*weak_mat_tmp83 - weak_mat_tmp185 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp11*weak_mat_tmp2 - weak_mat_tmp182);
        const s_t weak_mat_tmp187 = -s_t(2)*weak_mat_tmp101;
        const s_t weak_mat_tmp188 = s_t(2)*weak_mat_tmp9;
        const s_t weak_mat_tmp189 = weak_mat_tmp7*(-weak_mat_tmp187 - weak_mat_tmp188);
        const s_t weak_mat_tmp190 = weak_mat_tmp104*weak_mat_tmp14;
        const s_t weak_mat_tmp191 = weak_mat_tmp190*weak_mat_tmp35;
        const s_t weak_mat_tmp192 = s_t(2)*weak_mat_tmp21;
        const s_t weak_mat_tmp193 = s_t(2)*weak_mat_tmp22;
        const s_t weak_mat_tmp194 = weak_mat_tmp192 + weak_mat_tmp193;
        const s_t weak_mat_tmp195 = weak_mat_tmp110*weak_mat_tmp56;
        const s_t weak_mat_tmp196 = weak_mat_tmp109*weak_mat_tmp64;
        const s_t weak_mat_tmp197 = weak_mat_tmp103*weak_mat_tmp15;
        const s_t weak_mat_tmp198 = weak_mat_tmp104*weak_mat_tmp15;
        const s_t weak_mat_tmp199 = weak_mat_tmp18*weak_mat_tmp198;
        const s_t weak_mat_tmp200 = gu7*weak_mat_tmp199 + weak_mat_tmp151*weak_mat_tmp197;
        const s_t weak_mat_tmp201 = gu6*weak_mat_tmp55;
        const s_t weak_mat_tmp202 = weak_mat_tmp109*weak_mat_tmp56;
        const s_t weak_mat_tmp203 = weak_mat_tmp156*weak_mat_tmp195 + weak_mat_tmp157*weak_mat_tmp202 + weak_mat_tmp43*(-weak_mat_tmp201 - weak_mat_tmp93);
        const s_t weak_mat_tmp204 = gu2*weak_mat_tmp18;
        const s_t weak_mat_tmp205 = weak_mat_tmp115*weak_mat_tmp197 + weak_mat_tmp198*weak_mat_tmp204;
        const s_t weak_mat_tmp206 = s_t(2)*weak_mat_tmp60;
        const s_t weak_mat_tmp207 = s_t(2)*weak_mat_tmp61;
        const s_t weak_mat_tmp208 = weak_mat_tmp120*weak_mat_tmp195 + weak_mat_tmp121*weak_mat_tmp202 + weak_mat_tmp43*(-weak_mat_tmp206 - weak_mat_tmp207);
        const s_t weak_mat_tmp209 = weak_mat_tmp1*weak_mat_tmp199 + weak_mat_tmp164*weak_mat_tmp197;
        const s_t weak_mat_tmp210 = gu3*weak_mat_tmp55;
        const s_t weak_mat_tmp211 = weak_mat_tmp170*weak_mat_tmp195 + weak_mat_tmp171*weak_mat_tmp202 + weak_mat_tmp43*(-weak_mat_tmp210 - weak_mat_tmp76);
        const s_t weak_mat_tmp212 = gu6*weak_mat_tmp129;
        const s_t weak_mat_tmp213 = gu6*weak_mat_tmp135;
        const s_t weak_mat_tmp214 = gu5*weak_mat_tmp199 + weak_mat_tmp133*weak_mat_tmp197 - weak_mat_tmp213;
        const s_t weak_mat_tmp215 = -s_t(2)*weak_mat_tmp86;
        const s_t weak_mat_tmp216 = gu6*weak_mat_tmp143;
        const s_t weak_mat_tmp217 = weak_mat_tmp141*weak_mat_tmp195 + weak_mat_tmp142*weak_mat_tmp202 - weak_mat_tmp216 + weak_mat_tmp43*(weak_mat_tmp215 + s_t(4)*weak_mat_tmp85);
        const s_t weak_mat_tmp218 = gu6*weak_mat_tmp199 - weak_mat_tmp152 + weak_mat_tmp197*weak_mat_tmp89;
        const s_t weak_mat_tmp219 = -s_t(2)*weak_mat_tmp124;
        const s_t weak_mat_tmp220 = -weak_mat_tmp158 + weak_mat_tmp195*weak_mat_tmp94 + weak_mat_tmp202*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp123 + weak_mat_tmp219);
        const s_t weak_mat_tmp221 = -weak_mat_tmp161;
        const s_t weak_mat_tmp222 = gu3*weak_mat_tmp199 + weak_mat_tmp166 + weak_mat_tmp197*weak_mat_tmp72;
        const s_t weak_mat_tmp223 = -s_t(2)*weak_mat_tmp176;
        const s_t weak_mat_tmp224 = weak_mat_tmp172 + weak_mat_tmp195*weak_mat_tmp78 + weak_mat_tmp202*weak_mat_tmp82 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp127 + weak_mat_tmp223);
        const s_t weak_mat_tmp225 = gu3*weak_mat_tmp129;
        const s_t weak_mat_tmp226 = -weak_mat_tmp225;
        const s_t weak_mat_tmp227 = gu3*weak_mat_tmp135;
        const s_t weak_mat_tmp228 = weak_mat_tmp165*weak_mat_tmp198 + weak_mat_tmp178*weak_mat_tmp197 + weak_mat_tmp227;
        const s_t weak_mat_tmp229 = -s_t(2)*weak_mat_tmp68;
        const s_t weak_mat_tmp230 = gu3*weak_mat_tmp143;
        const s_t weak_mat_tmp231 = weak_mat_tmp183*weak_mat_tmp195 + weak_mat_tmp184*weak_mat_tmp202 + weak_mat_tmp230 + weak_mat_tmp43*(weak_mat_tmp229 + s_t(4)*weak_mat_tmp66);
        const s_t weak_mat_tmp232 = s_t(2)*weak_mat_tmp112;
        const s_t weak_mat_tmp233 = -s_t(2)*weak_mat_tmp10;
        const s_t weak_mat_tmp234 = weak_mat_tmp7*(weak_mat_tmp232 + weak_mat_tmp233);
        const s_t weak_mat_tmp235 = weak_mat_tmp115*weak_mat_tmp14;
        const s_t weak_mat_tmp236 = weak_mat_tmp235*weak_mat_tmp35;
        const s_t weak_mat_tmp237 = weak_mat_tmp121*weak_mat_tmp56;
        const s_t weak_mat_tmp238 = weak_mat_tmp120*weak_mat_tmp64;
        const s_t weak_mat_tmp239 = weak_mat_tmp15*weak_mat_tmp204;
        const s_t weak_mat_tmp240 = weak_mat_tmp115*weak_mat_tmp15;
        const s_t weak_mat_tmp241 = weak_mat_tmp18*weak_mat_tmp240;
        const s_t weak_mat_tmp242 = gu5*weak_mat_tmp241 + weak_mat_tmp133*weak_mat_tmp239;
        const s_t weak_mat_tmp243 = weak_mat_tmp120*weak_mat_tmp56;
        const s_t weak_mat_tmp244 = weak_mat_tmp141*weak_mat_tmp237 + weak_mat_tmp142*weak_mat_tmp243 + weak_mat_tmp43*(-weak_mat_tmp210 - weak_mat_tmp77);
        const s_t weak_mat_tmp245 = weak_mat_tmp165*weak_mat_tmp240 + weak_mat_tmp178*weak_mat_tmp239;
        const s_t weak_mat_tmp246 = weak_mat_tmp183*weak_mat_tmp237 + weak_mat_tmp184*weak_mat_tmp243 + weak_mat_tmp43*(-weak_mat_tmp201 - weak_mat_tmp92);
        const s_t weak_mat_tmp247 = gu3*weak_mat_tmp18;
        const s_t weak_mat_tmp248 = -weak_mat_tmp136 + weak_mat_tmp239*weak_mat_tmp72 + weak_mat_tmp240*weak_mat_tmp247;
        const s_t weak_mat_tmp249 = -s_t(2)*weak_mat_tmp146;
        const s_t weak_mat_tmp250 = -weak_mat_tmp144 + weak_mat_tmp237*weak_mat_tmp78 + weak_mat_tmp243*weak_mat_tmp82 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp139 + weak_mat_tmp249);
        const s_t weak_mat_tmp251 = gu7*weak_mat_tmp241 + weak_mat_tmp151*weak_mat_tmp239 - weak_mat_tmp227;
        const s_t weak_mat_tmp252 = s_t(2)*weak_mat_tmp66;
        const s_t weak_mat_tmp253 = weak_mat_tmp156*weak_mat_tmp237 + weak_mat_tmp157*weak_mat_tmp243 - weak_mat_tmp230 + weak_mat_tmp43*(s_t(4)*gu2*gu7 - weak_mat_tmp252);
        const s_t weak_mat_tmp254 = -weak_mat_tmp175;
        const s_t weak_mat_tmp255 = gu6*weak_mat_tmp241 + weak_mat_tmp179 + weak_mat_tmp239*weak_mat_tmp89;
        const s_t weak_mat_tmp256 = -s_t(2)*weak_mat_tmp162;
        const s_t weak_mat_tmp257 = weak_mat_tmp185 + weak_mat_tmp237*weak_mat_tmp94 + weak_mat_tmp243*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp128 + weak_mat_tmp256);
        const s_t weak_mat_tmp258 = -weak_mat_tmp212;
        const s_t weak_mat_tmp259 = weak_mat_tmp1*weak_mat_tmp241 + weak_mat_tmp164*weak_mat_tmp239 + weak_mat_tmp213;
        const s_t weak_mat_tmp260 = s_t(2)*weak_mat_tmp85;
        const s_t weak_mat_tmp261 = weak_mat_tmp170*weak_mat_tmp237 + weak_mat_tmp171*weak_mat_tmp243 + weak_mat_tmp216 + weak_mat_tmp43*(s_t(4)*gu2*weak_mat_tmp1 - weak_mat_tmp260);
        const s_t weak_mat_tmp262 = weak_mat_tmp7*(-weak_mat_tmp229 - weak_mat_tmp252);
        const s_t weak_mat_tmp263 = weak_mat_tmp14*weak_mat_tmp72;
        const s_t weak_mat_tmp264 = weak_mat_tmp263*weak_mat_tmp35;
        const s_t weak_mat_tmp265 = s_t(2)*weak_mat_tmp29;
        const s_t weak_mat_tmp266 = weak_mat_tmp265 + weak_mat_tmp38;
        const s_t weak_mat_tmp267 = s_t(2)*weak_mat_tmp25;
        const s_t weak_mat_tmp268 = weak_mat_tmp267 + weak_mat_tmp40;
        const s_t weak_mat_tmp269 = weak_mat_tmp56*weak_mat_tmp78;
        const s_t weak_mat_tmp270 = weak_mat_tmp64*weak_mat_tmp78;
        const s_t weak_mat_tmp271 = weak_mat_tmp15*weak_mat_tmp247;
        const s_t weak_mat_tmp272 = weak_mat_tmp15*weak_mat_tmp72;
        const s_t weak_mat_tmp273 = weak_mat_tmp18*weak_mat_tmp272;
        const s_t weak_mat_tmp274 = gu6*weak_mat_tmp273 + weak_mat_tmp271*weak_mat_tmp89;
        const s_t weak_mat_tmp275 = weak_mat_tmp2*weak_mat_tmp80;
        const s_t weak_mat_tmp276 = gu7*weak_mat_tmp81;
        const s_t weak_mat_tmp277 = weak_mat_tmp56*weak_mat_tmp82;
        const s_t weak_mat_tmp278 = weak_mat_tmp269*weak_mat_tmp98 + weak_mat_tmp277*weak_mat_tmp94 + weak_mat_tmp43*(-weak_mat_tmp275 - weak_mat_tmp276);
        const s_t weak_mat_tmp279 = gu5*weak_mat_tmp273 + weak_mat_tmp133*weak_mat_tmp271;
        const s_t weak_mat_tmp280 = s_t(2)*weak_mat_tmp51;
        const s_t weak_mat_tmp281 = weak_mat_tmp141*weak_mat_tmp277 + weak_mat_tmp142*weak_mat_tmp269 + weak_mat_tmp43*(-weak_mat_tmp119 - weak_mat_tmp280);
        const s_t weak_mat_tmp282 = weak_mat_tmp1*weak_mat_tmp18;
        const s_t weak_mat_tmp283 = weak_mat_tmp164*weak_mat_tmp271 + weak_mat_tmp272*weak_mat_tmp282;
        const s_t weak_mat_tmp284 = s_t(2)*weak_mat_tmp46;
        const s_t weak_mat_tmp285 = weak_mat_tmp170*weak_mat_tmp277 + weak_mat_tmp171*weak_mat_tmp269 + weak_mat_tmp43*(-weak_mat_tmp107 - weak_mat_tmp284);
        const s_t weak_mat_tmp286 = gu2*weak_mat_tmp129;
        const s_t weak_mat_tmp287 = gu2*weak_mat_tmp135;
        const s_t weak_mat_tmp288 = gu7*weak_mat_tmp273 + weak_mat_tmp151*weak_mat_tmp271 - weak_mat_tmp287;
        const s_t weak_mat_tmp289 = gu2*weak_mat_tmp143;
        const s_t weak_mat_tmp290 = weak_mat_tmp156*weak_mat_tmp277 + weak_mat_tmp157*weak_mat_tmp269 - weak_mat_tmp289 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp112 + weak_mat_tmp233);
        const s_t weak_mat_tmp291 = gu1*weak_mat_tmp129;
        const s_t weak_mat_tmp292 = -weak_mat_tmp291;
        const s_t weak_mat_tmp293 = weak_mat_tmp103*weak_mat_tmp134;
        const s_t weak_mat_tmp294 = weak_mat_tmp165*weak_mat_tmp272 + weak_mat_tmp178*weak_mat_tmp271 + weak_mat_tmp293;
        const s_t weak_mat_tmp295 = gu1*weak_mat_tmp143;
        const s_t weak_mat_tmp296 = weak_mat_tmp183*weak_mat_tmp277 + weak_mat_tmp184*weak_mat_tmp269 + weak_mat_tmp295 + weak_mat_tmp43*(weak_mat_tmp187 + s_t(4)*weak_mat_tmp9);
        const s_t weak_mat_tmp297 = weak_mat_tmp7*(-weak_mat_tmp182 - weak_mat_tmp256);
        const s_t weak_mat_tmp298 = weak_mat_tmp14*weak_mat_tmp164;
        const s_t weak_mat_tmp299 = weak_mat_tmp298*weak_mat_tmp35;
        const s_t weak_mat_tmp300 = s_t(2)*weak_mat_tmp23;
        const s_t weak_mat_tmp301 = weak_mat_tmp193 + weak_mat_tmp300;
        const s_t weak_mat_tmp302 = weak_mat_tmp171*weak_mat_tmp56;
        const s_t weak_mat_tmp303 = weak_mat_tmp170*weak_mat_tmp64;
        const s_t weak_mat_tmp304 = weak_mat_tmp15*weak_mat_tmp164;
        const s_t weak_mat_tmp305 = weak_mat_tmp18*weak_mat_tmp304;
        const s_t weak_mat_tmp306 = weak_mat_tmp15*weak_mat_tmp282;
        const s_t weak_mat_tmp307 = gu7*weak_mat_tmp305 + weak_mat_tmp151*weak_mat_tmp306;
        const s_t weak_mat_tmp308 = gu6*weak_mat_tmp79;
        const s_t weak_mat_tmp309 = weak_mat_tmp170*weak_mat_tmp56;
        const s_t weak_mat_tmp310 = weak_mat_tmp156*weak_mat_tmp302 + weak_mat_tmp157*weak_mat_tmp309 + weak_mat_tmp43*(-weak_mat_tmp275 - weak_mat_tmp308);
        const s_t weak_mat_tmp311 = gu5*weak_mat_tmp18;
        const s_t weak_mat_tmp312 = weak_mat_tmp133*weak_mat_tmp306 + weak_mat_tmp304*weak_mat_tmp311;
        const s_t weak_mat_tmp313 = s_t(2)*weak_mat_tmp59;
        const s_t weak_mat_tmp314 = weak_mat_tmp141*weak_mat_tmp302 + weak_mat_tmp142*weak_mat_tmp309 + weak_mat_tmp43*(-weak_mat_tmp207 - weak_mat_tmp313);
        const s_t weak_mat_tmp315 = -weak_mat_tmp286;
        const s_t weak_mat_tmp316 = gu6*weak_mat_tmp305 + weak_mat_tmp287 + weak_mat_tmp306*weak_mat_tmp89;
        const s_t weak_mat_tmp317 = weak_mat_tmp289 + weak_mat_tmp302*weak_mat_tmp94 + weak_mat_tmp309*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*gu6*weak_mat_tmp1 - weak_mat_tmp232);
        const s_t weak_mat_tmp318 = weak_mat_tmp11*weak_mat_tmp129;
        const s_t weak_mat_tmp319 = weak_mat_tmp134*weak_mat_tmp19;
        const s_t weak_mat_tmp320 = weak_mat_tmp165*weak_mat_tmp304 + weak_mat_tmp178*weak_mat_tmp306 - weak_mat_tmp319;
        const s_t weak_mat_tmp321 = weak_mat_tmp11*weak_mat_tmp143;
        const s_t weak_mat_tmp322 = weak_mat_tmp183*weak_mat_tmp302 + weak_mat_tmp184*weak_mat_tmp309 - weak_mat_tmp321 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp1*weak_mat_tmp2 - weak_mat_tmp4);
        const s_t weak_mat_tmp323 = weak_mat_tmp7*(weak_mat_tmp155 + weak_mat_tmp219);
        const s_t weak_mat_tmp324 = weak_mat_tmp133*weak_mat_tmp14;
        const s_t weak_mat_tmp325 = weak_mat_tmp324*weak_mat_tmp35;
        const s_t weak_mat_tmp326 = weak_mat_tmp142*weak_mat_tmp56;
        const s_t weak_mat_tmp327 = weak_mat_tmp141*weak_mat_tmp64;
        const s_t weak_mat_tmp328 = weak_mat_tmp15*weak_mat_tmp311;
        const s_t weak_mat_tmp329 = weak_mat_tmp133*weak_mat_tmp15;
        const s_t weak_mat_tmp330 = weak_mat_tmp165*weak_mat_tmp329 + weak_mat_tmp178*weak_mat_tmp328;
        const s_t weak_mat_tmp331 = weak_mat_tmp141*weak_mat_tmp56;
        const s_t weak_mat_tmp332 = weak_mat_tmp183*weak_mat_tmp326 + weak_mat_tmp184*weak_mat_tmp331 + weak_mat_tmp43*(-weak_mat_tmp276 - weak_mat_tmp308);
        const s_t weak_mat_tmp333 = gu6*weak_mat_tmp18;
        const s_t weak_mat_tmp334 = -weak_mat_tmp293 + weak_mat_tmp328*weak_mat_tmp89 + weak_mat_tmp329*weak_mat_tmp333;
        const s_t weak_mat_tmp335 = -weak_mat_tmp295 + weak_mat_tmp326*weak_mat_tmp94 + weak_mat_tmp331*weak_mat_tmp98 + weak_mat_tmp43*(s_t(4)*gu5*gu6 - weak_mat_tmp188);
        const s_t weak_mat_tmp336 = -weak_mat_tmp318;
        const s_t weak_mat_tmp337 = gu7*weak_mat_tmp18;
        const s_t weak_mat_tmp338 = weak_mat_tmp151*weak_mat_tmp328 + weak_mat_tmp319 + weak_mat_tmp329*weak_mat_tmp337;
        const s_t weak_mat_tmp339 = weak_mat_tmp156*weak_mat_tmp326 + weak_mat_tmp157*weak_mat_tmp331 + weak_mat_tmp321 + weak_mat_tmp43*(s_t(4)*weak_mat_tmp0 + weak_mat_tmp6);
        const s_t weak_mat_tmp340 = weak_mat_tmp7*(weak_mat_tmp215 + weak_mat_tmp260);
        const s_t weak_mat_tmp341 = weak_mat_tmp14*weak_mat_tmp89;
        const s_t weak_mat_tmp342 = weak_mat_tmp341*weak_mat_tmp35;
        const s_t weak_mat_tmp343 = weak_mat_tmp265 + weak_mat_tmp37;
        const s_t weak_mat_tmp344 = weak_mat_tmp267 + weak_mat_tmp41;
        const s_t weak_mat_tmp345 = weak_mat_tmp56*weak_mat_tmp94;
        const s_t weak_mat_tmp346 = weak_mat_tmp64*weak_mat_tmp94;
        const s_t weak_mat_tmp347 = weak_mat_tmp15*weak_mat_tmp333;
        const s_t weak_mat_tmp348 = weak_mat_tmp15*weak_mat_tmp89;
        const s_t weak_mat_tmp349 = weak_mat_tmp151*weak_mat_tmp347 + weak_mat_tmp337*weak_mat_tmp348;
        const s_t weak_mat_tmp350 = weak_mat_tmp56*weak_mat_tmp98;
        const s_t weak_mat_tmp351 = weak_mat_tmp156*weak_mat_tmp350 + weak_mat_tmp157*weak_mat_tmp345 + weak_mat_tmp43*(-weak_mat_tmp108 - weak_mat_tmp284);
        const s_t weak_mat_tmp352 = weak_mat_tmp165*weak_mat_tmp348 + weak_mat_tmp178*weak_mat_tmp347;
        const s_t weak_mat_tmp353 = weak_mat_tmp183*weak_mat_tmp350 + weak_mat_tmp184*weak_mat_tmp345 + weak_mat_tmp43*(-weak_mat_tmp118 - weak_mat_tmp280);
        const s_t weak_mat_tmp354 = weak_mat_tmp7*(weak_mat_tmp140 + weak_mat_tmp249);
        const s_t weak_mat_tmp355 = weak_mat_tmp14*weak_mat_tmp151;
        const s_t weak_mat_tmp356 = weak_mat_tmp35*weak_mat_tmp355;
        const s_t weak_mat_tmp357 = weak_mat_tmp192 + weak_mat_tmp300;
        const s_t weak_mat_tmp358 = weak_mat_tmp156*weak_mat_tmp56;
        const s_t weak_mat_tmp359 = weak_mat_tmp156*weak_mat_tmp64;
        const s_t weak_mat_tmp360 = weak_mat_tmp15*weak_mat_tmp151*weak_mat_tmp165 + weak_mat_tmp15*weak_mat_tmp178*weak_mat_tmp337;
        const s_t weak_mat_tmp361 = weak_mat_tmp183*weak_mat_tmp56;
        const s_t weak_mat_tmp362 = weak_mat_tmp157*weak_mat_tmp361 + weak_mat_tmp184*weak_mat_tmp358 + weak_mat_tmp43*(-weak_mat_tmp206 - weak_mat_tmp313);
        const s_t weak_mat_tmp363 = weak_mat_tmp7*(-weak_mat_tmp169 - weak_mat_tmp223);
        const s_t weak_mat_tmp364 = weak_mat_tmp14*weak_mat_tmp178;
        const s_t weak_mat_tmp365 = weak_mat_tmp35*weak_mat_tmp364;
        const s_t weak_mat_tmp366 = weak_mat_tmp183*weak_mat_tmp64;
        const s_t material0 = trial_grad0*(iso_history_qp[0] + iso_relaxation_gamma*(C01*(weak_mat_tmp43*(weak_mat_tmp39 + weak_mat_tmp42) + s_t(2)*weak_mat_tmp44*weak_mat_tmp57 + weak_mat_tmp58*weak_mat_tmp65) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp17*weak_mat_tmp19 + weak_mat_tmp20*weak_mat_tmp36)) + weak_mat_tmp3*weak_mat_tmp8) + trial_grad1*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp65 + weak_mat_tmp111) + C10*(weak_mat_tmp102*weak_mat_tmp36 + weak_mat_tmp105)) + weak_mat_tmp100*weak_mat_tmp8) + trial_grad2*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp65 + weak_mat_tmp122) + C10*(weak_mat_tmp114*weak_mat_tmp36 + weak_mat_tmp116)) + weak_mat_tmp113*weak_mat_tmp8) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp65*weak_mat_tmp75 + weak_mat_tmp84) + C10*(weak_mat_tmp36*weak_mat_tmp69 + weak_mat_tmp74)) + weak_mat_tmp67*weak_mat_tmp8) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp65 + weak_mat_tmp173) + C10*(weak_mat_tmp163*weak_mat_tmp36 + weak_mat_tmp167)) + weak_mat_tmp160*weak_mat_tmp8 + weak_mat_tmp161) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp65 + weak_mat_tmp145) + C10*(weak_mat_tmp132*weak_mat_tmp36 + weak_mat_tmp137)) + weak_mat_tmp125*weak_mat_tmp8 + weak_mat_tmp131) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp65*weak_mat_tmp91 + weak_mat_tmp99) + C10*(weak_mat_tmp36*weak_mat_tmp88 + weak_mat_tmp90)) + weak_mat_tmp8*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp65 + weak_mat_tmp159) + C10*(weak_mat_tmp150*weak_mat_tmp36 + weak_mat_tmp153)) + weak_mat_tmp147*weak_mat_tmp8 + weak_mat_tmp149) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp65 + weak_mat_tmp186) + C10*(weak_mat_tmp177*weak_mat_tmp36 + weak_mat_tmp180)) + weak_mat_tmp174*weak_mat_tmp8 + weak_mat_tmp175);
        const s_t material1 = trial_grad0*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp111 + weak_mat_tmp196*weak_mat_tmp58) + C10*(weak_mat_tmp105 + weak_mat_tmp191*weak_mat_tmp20)) + weak_mat_tmp189*weak_mat_tmp3) + trial_grad1*(iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp196 + s_t(2)*weak_mat_tmp109*weak_mat_tmp195 + weak_mat_tmp43*(weak_mat_tmp194 + weak_mat_tmp39)) + C10*(weak_mat_tmp102*weak_mat_tmp191 + s_t(4)*weak_mat_tmp103*weak_mat_tmp190 + weak_mat_tmp15)) + weak_mat_tmp100*weak_mat_tmp189) + trial_grad2*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp196 + weak_mat_tmp208) + C10*(weak_mat_tmp114*weak_mat_tmp191 + weak_mat_tmp205)) + weak_mat_tmp113*weak_mat_tmp189) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp196*weak_mat_tmp75 + weak_mat_tmp224) + C10*(weak_mat_tmp191*weak_mat_tmp69 + weak_mat_tmp222)) + weak_mat_tmp189*weak_mat_tmp67 + weak_mat_tmp221) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp196 + weak_mat_tmp211) + C10*(weak_mat_tmp163*weak_mat_tmp191 + weak_mat_tmp209)) + weak_mat_tmp160*weak_mat_tmp189) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp196 + weak_mat_tmp217) + C10*(weak_mat_tmp132*weak_mat_tmp191 + weak_mat_tmp214)) + weak_mat_tmp125*weak_mat_tmp189 + weak_mat_tmp212) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp196*weak_mat_tmp91 + weak_mat_tmp220) + C10*(weak_mat_tmp191*weak_mat_tmp88 + weak_mat_tmp218)) + weak_mat_tmp148 + weak_mat_tmp189*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp196 + weak_mat_tmp203) + C10*(weak_mat_tmp150*weak_mat_tmp191 + weak_mat_tmp200)) + weak_mat_tmp147*weak_mat_tmp189) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp196 + weak_mat_tmp231) + C10*(weak_mat_tmp177*weak_mat_tmp191 + weak_mat_tmp228)) + weak_mat_tmp174*weak_mat_tmp189 + weak_mat_tmp226);
        const s_t material2 = trial_grad0*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp122 + weak_mat_tmp238*weak_mat_tmp58) + C10*(weak_mat_tmp116 + weak_mat_tmp20*weak_mat_tmp236)) + weak_mat_tmp234*weak_mat_tmp3) + trial_grad1*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp238 + weak_mat_tmp208) + C10*(weak_mat_tmp102*weak_mat_tmp236 + weak_mat_tmp205)) + weak_mat_tmp100*weak_mat_tmp234) + trial_grad2*(iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp238 + s_t(2)*weak_mat_tmp120*weak_mat_tmp237 + weak_mat_tmp43*(weak_mat_tmp194 + weak_mat_tmp42)) + C10*(weak_mat_tmp114*weak_mat_tmp236 + weak_mat_tmp15 + s_t(4)*weak_mat_tmp204*weak_mat_tmp235)) + weak_mat_tmp113*weak_mat_tmp234) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp238*weak_mat_tmp75 + weak_mat_tmp250) + C10*(weak_mat_tmp236*weak_mat_tmp69 + weak_mat_tmp248)) + weak_mat_tmp130 + weak_mat_tmp234*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp238 + weak_mat_tmp261) + C10*(weak_mat_tmp163*weak_mat_tmp236 + weak_mat_tmp259)) + weak_mat_tmp160*weak_mat_tmp234 + weak_mat_tmp258) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp238 + weak_mat_tmp244) + C10*(weak_mat_tmp132*weak_mat_tmp236 + weak_mat_tmp242)) + weak_mat_tmp125*weak_mat_tmp234) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp238*weak_mat_tmp91 + weak_mat_tmp257) + C10*(weak_mat_tmp236*weak_mat_tmp88 + weak_mat_tmp255)) + weak_mat_tmp234*weak_mat_tmp87 + weak_mat_tmp254) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp238 + weak_mat_tmp253) + C10*(weak_mat_tmp150*weak_mat_tmp236 + weak_mat_tmp251)) + weak_mat_tmp147*weak_mat_tmp234 + weak_mat_tmp225) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp238 + weak_mat_tmp246) + C10*(weak_mat_tmp177*weak_mat_tmp236 + weak_mat_tmp245)) + weak_mat_tmp174*weak_mat_tmp234);
        const s_t material3 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp270*weak_mat_tmp58 + weak_mat_tmp84) + C10*(weak_mat_tmp20*weak_mat_tmp264 + weak_mat_tmp74)) + weak_mat_tmp262*weak_mat_tmp3) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp270 + weak_mat_tmp224) + C10*(weak_mat_tmp102*weak_mat_tmp264 + weak_mat_tmp222)) + weak_mat_tmp100*weak_mat_tmp262 + weak_mat_tmp221) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp270 + weak_mat_tmp250) + C10*(weak_mat_tmp114*weak_mat_tmp264 + weak_mat_tmp248)) + weak_mat_tmp113*weak_mat_tmp262 + weak_mat_tmp130) + trial_grad3*(iso_history_qp[0] + iso_relaxation_gamma*(C01*(s_t(2)*weak_mat_tmp269*weak_mat_tmp82 + weak_mat_tmp270*weak_mat_tmp75 + weak_mat_tmp43*(weak_mat_tmp266 + weak_mat_tmp268)) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp247*weak_mat_tmp263 + weak_mat_tmp264*weak_mat_tmp69)) + weak_mat_tmp262*weak_mat_tmp67) + trial_grad4*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp270 + weak_mat_tmp285) + C10*(weak_mat_tmp163*weak_mat_tmp264 + weak_mat_tmp283)) + weak_mat_tmp160*weak_mat_tmp262) + trial_grad5*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp270 + weak_mat_tmp281) + C10*(weak_mat_tmp132*weak_mat_tmp264 + weak_mat_tmp279)) + weak_mat_tmp125*weak_mat_tmp262) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp270*weak_mat_tmp91 + weak_mat_tmp278) + C10*(weak_mat_tmp264*weak_mat_tmp88 + weak_mat_tmp274)) + weak_mat_tmp262*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp270 + weak_mat_tmp290) + C10*(weak_mat_tmp150*weak_mat_tmp264 + weak_mat_tmp288)) + weak_mat_tmp147*weak_mat_tmp262 + weak_mat_tmp286) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp270 + weak_mat_tmp296) + C10*(weak_mat_tmp177*weak_mat_tmp264 + weak_mat_tmp294)) + weak_mat_tmp174*weak_mat_tmp262 + weak_mat_tmp292);
        const s_t material4 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp173 + weak_mat_tmp303*weak_mat_tmp58) + C10*(weak_mat_tmp167 + weak_mat_tmp20*weak_mat_tmp299)) + weak_mat_tmp161 + weak_mat_tmp297*weak_mat_tmp3) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp303 + weak_mat_tmp211) + C10*(weak_mat_tmp102*weak_mat_tmp299 + weak_mat_tmp209)) + weak_mat_tmp100*weak_mat_tmp297) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp303 + weak_mat_tmp261) + C10*(weak_mat_tmp114*weak_mat_tmp299 + weak_mat_tmp259)) + weak_mat_tmp113*weak_mat_tmp297 + weak_mat_tmp258) + trial_grad3*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp285 + weak_mat_tmp303*weak_mat_tmp75) + C10*(weak_mat_tmp283 + weak_mat_tmp299*weak_mat_tmp69)) + weak_mat_tmp297*weak_mat_tmp67) + trial_grad4*(iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp303 + s_t(2)*weak_mat_tmp170*weak_mat_tmp302 + weak_mat_tmp43*(weak_mat_tmp266 + weak_mat_tmp301)) + C10*(weak_mat_tmp15 + weak_mat_tmp163*weak_mat_tmp299 + s_t(4)*weak_mat_tmp282*weak_mat_tmp298)) + weak_mat_tmp160*weak_mat_tmp297) + trial_grad5*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp303 + weak_mat_tmp314) + C10*(weak_mat_tmp132*weak_mat_tmp299 + weak_mat_tmp312)) + weak_mat_tmp125*weak_mat_tmp297) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp303*weak_mat_tmp91 + weak_mat_tmp317) + C10*(weak_mat_tmp299*weak_mat_tmp88 + weak_mat_tmp316)) + weak_mat_tmp297*weak_mat_tmp87 + weak_mat_tmp315) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp303 + weak_mat_tmp310) + C10*(weak_mat_tmp150*weak_mat_tmp299 + weak_mat_tmp307)) + weak_mat_tmp147*weak_mat_tmp297) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp303 + weak_mat_tmp322) + C10*(weak_mat_tmp177*weak_mat_tmp299 + weak_mat_tmp320)) + weak_mat_tmp174*weak_mat_tmp297 + weak_mat_tmp318);
        const s_t material5 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp145 + weak_mat_tmp327*weak_mat_tmp58) + C10*(weak_mat_tmp137 + weak_mat_tmp20*weak_mat_tmp325)) + weak_mat_tmp131 + weak_mat_tmp3*weak_mat_tmp323) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp327 + weak_mat_tmp217) + C10*(weak_mat_tmp102*weak_mat_tmp325 + weak_mat_tmp214)) + weak_mat_tmp100*weak_mat_tmp323 + weak_mat_tmp212) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp327 + weak_mat_tmp244) + C10*(weak_mat_tmp114*weak_mat_tmp325 + weak_mat_tmp242)) + weak_mat_tmp113*weak_mat_tmp323) + trial_grad3*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp281 + weak_mat_tmp327*weak_mat_tmp75) + C10*(weak_mat_tmp279 + weak_mat_tmp325*weak_mat_tmp69)) + weak_mat_tmp323*weak_mat_tmp67) + trial_grad4*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp327 + weak_mat_tmp314) + C10*(weak_mat_tmp163*weak_mat_tmp325 + weak_mat_tmp312)) + weak_mat_tmp160*weak_mat_tmp323) + trial_grad5*(iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp327 + s_t(2)*weak_mat_tmp141*weak_mat_tmp326 + weak_mat_tmp43*(weak_mat_tmp268 + weak_mat_tmp301)) + C10*(weak_mat_tmp132*weak_mat_tmp325 + weak_mat_tmp15 + s_t(4)*weak_mat_tmp311*weak_mat_tmp324)) + weak_mat_tmp125*weak_mat_tmp323) + trial_grad6*(iso_relaxation_gamma*(C01*(weak_mat_tmp327*weak_mat_tmp91 + weak_mat_tmp335) + C10*(weak_mat_tmp325*weak_mat_tmp88 + weak_mat_tmp334)) + weak_mat_tmp291 + weak_mat_tmp323*weak_mat_tmp87) + trial_grad7*(iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp327 + weak_mat_tmp339) + C10*(weak_mat_tmp150*weak_mat_tmp325 + weak_mat_tmp338)) + weak_mat_tmp147*weak_mat_tmp323 + weak_mat_tmp336) + trial_grad8*(iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp327 + weak_mat_tmp332) + C10*(weak_mat_tmp177*weak_mat_tmp325 + weak_mat_tmp330)) + weak_mat_tmp174*weak_mat_tmp323);
        const s_t material6 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp346*weak_mat_tmp58 + weak_mat_tmp99) + C10*(weak_mat_tmp20*weak_mat_tmp342 + weak_mat_tmp90)) + weak_mat_tmp3*weak_mat_tmp340) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp346 + weak_mat_tmp220) + C10*(weak_mat_tmp102*weak_mat_tmp342 + weak_mat_tmp218)) + weak_mat_tmp100*weak_mat_tmp340 + weak_mat_tmp148) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp346 + weak_mat_tmp257) + C10*(weak_mat_tmp114*weak_mat_tmp342 + weak_mat_tmp255)) + weak_mat_tmp113*weak_mat_tmp340 + weak_mat_tmp254) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp278 + weak_mat_tmp346*weak_mat_tmp75) + C10*(weak_mat_tmp274 + weak_mat_tmp342*weak_mat_tmp69)) + weak_mat_tmp340*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp346 + weak_mat_tmp317) + C10*(weak_mat_tmp163*weak_mat_tmp342 + weak_mat_tmp316)) + weak_mat_tmp160*weak_mat_tmp340 + weak_mat_tmp315) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp346 + weak_mat_tmp335) + C10*(weak_mat_tmp132*weak_mat_tmp342 + weak_mat_tmp334)) + weak_mat_tmp125*weak_mat_tmp340 + weak_mat_tmp291) + trial_grad6*(iso_history_qp[0] + iso_relaxation_gamma*(C01*(s_t(2)*weak_mat_tmp345*weak_mat_tmp98 + weak_mat_tmp346*weak_mat_tmp91 + weak_mat_tmp43*(weak_mat_tmp343 + weak_mat_tmp344)) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp333*weak_mat_tmp341 + weak_mat_tmp342*weak_mat_tmp88)) + weak_mat_tmp340*weak_mat_tmp87) + trial_grad7*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp346 + weak_mat_tmp351) + C10*(weak_mat_tmp150*weak_mat_tmp342 + weak_mat_tmp349)) + weak_mat_tmp147*weak_mat_tmp340) + trial_grad8*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp346 + weak_mat_tmp353) + C10*(weak_mat_tmp177*weak_mat_tmp342 + weak_mat_tmp352)) + weak_mat_tmp174*weak_mat_tmp340);
        const s_t material7 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp159 + weak_mat_tmp359*weak_mat_tmp58) + C10*(weak_mat_tmp153 + weak_mat_tmp20*weak_mat_tmp356)) + weak_mat_tmp149 + weak_mat_tmp3*weak_mat_tmp354) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp359 + weak_mat_tmp203) + C10*(weak_mat_tmp102*weak_mat_tmp356 + weak_mat_tmp200)) + weak_mat_tmp100*weak_mat_tmp354) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp359 + weak_mat_tmp253) + C10*(weak_mat_tmp114*weak_mat_tmp356 + weak_mat_tmp251)) + weak_mat_tmp113*weak_mat_tmp354 + weak_mat_tmp225) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp290 + weak_mat_tmp359*weak_mat_tmp75) + C10*(weak_mat_tmp288 + weak_mat_tmp356*weak_mat_tmp69)) + weak_mat_tmp286 + weak_mat_tmp354*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp359 + weak_mat_tmp310) + C10*(weak_mat_tmp163*weak_mat_tmp356 + weak_mat_tmp307)) + weak_mat_tmp160*weak_mat_tmp354) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp359 + weak_mat_tmp339) + C10*(weak_mat_tmp132*weak_mat_tmp356 + weak_mat_tmp338)) + weak_mat_tmp125*weak_mat_tmp354 + weak_mat_tmp336) + trial_grad6*(iso_history_qp[3] + iso_relaxation_gamma*(C01*(weak_mat_tmp351 + weak_mat_tmp359*weak_mat_tmp91) + C10*(weak_mat_tmp349 + weak_mat_tmp356*weak_mat_tmp88)) + weak_mat_tmp354*weak_mat_tmp87) + trial_grad7*(iso_history_qp[1] + iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp359 + s_t(2)*weak_mat_tmp157*weak_mat_tmp358 + weak_mat_tmp43*(weak_mat_tmp343 + weak_mat_tmp357)) + C10*(weak_mat_tmp15 + weak_mat_tmp150*weak_mat_tmp356 + s_t(4)*weak_mat_tmp337*weak_mat_tmp355)) + weak_mat_tmp147*weak_mat_tmp354) + trial_grad8*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp359 + weak_mat_tmp362) + C10*(weak_mat_tmp177*weak_mat_tmp356 + weak_mat_tmp360)) + weak_mat_tmp174*weak_mat_tmp354);
        const s_t material8 = trial_grad0*(iso_relaxation_gamma*(C01*(weak_mat_tmp186 + weak_mat_tmp366*weak_mat_tmp58) + C10*(weak_mat_tmp180 + weak_mat_tmp20*weak_mat_tmp365)) + weak_mat_tmp175 + weak_mat_tmp3*weak_mat_tmp363) + trial_grad1*(iso_relaxation_gamma*(C01*(weak_mat_tmp106*weak_mat_tmp366 + weak_mat_tmp231) + C10*(weak_mat_tmp102*weak_mat_tmp365 + weak_mat_tmp228)) + weak_mat_tmp100*weak_mat_tmp363 + weak_mat_tmp226) + trial_grad2*(iso_relaxation_gamma*(C01*(weak_mat_tmp117*weak_mat_tmp366 + weak_mat_tmp246) + C10*(weak_mat_tmp114*weak_mat_tmp365 + weak_mat_tmp245)) + weak_mat_tmp113*weak_mat_tmp363) + trial_grad3*(iso_relaxation_gamma*(C01*(weak_mat_tmp296 + weak_mat_tmp366*weak_mat_tmp75) + C10*(weak_mat_tmp294 + weak_mat_tmp365*weak_mat_tmp69)) + weak_mat_tmp292 + weak_mat_tmp363*weak_mat_tmp67) + trial_grad4*(iso_relaxation_gamma*(C01*(weak_mat_tmp168*weak_mat_tmp366 + weak_mat_tmp322) + C10*(weak_mat_tmp163*weak_mat_tmp365 + weak_mat_tmp320)) + weak_mat_tmp160*weak_mat_tmp363 + weak_mat_tmp318) + trial_grad5*(iso_relaxation_gamma*(C01*(weak_mat_tmp138*weak_mat_tmp366 + weak_mat_tmp332) + C10*(weak_mat_tmp132*weak_mat_tmp365 + weak_mat_tmp330)) + weak_mat_tmp125*weak_mat_tmp363) + trial_grad6*(iso_history_qp[4] + iso_relaxation_gamma*(C01*(weak_mat_tmp353 + weak_mat_tmp366*weak_mat_tmp91) + C10*(weak_mat_tmp352 + weak_mat_tmp365*weak_mat_tmp88)) + weak_mat_tmp363*weak_mat_tmp87) + trial_grad7*(iso_history_qp[5] + iso_relaxation_gamma*(C01*(weak_mat_tmp154*weak_mat_tmp366 + weak_mat_tmp362) + C10*(weak_mat_tmp150*weak_mat_tmp365 + weak_mat_tmp360)) + weak_mat_tmp147*weak_mat_tmp363) + trial_grad8*(iso_history_qp[2] + iso_relaxation_gamma*(C01*(weak_mat_tmp181*weak_mat_tmp366 + s_t(2)*weak_mat_tmp184*weak_mat_tmp361 + weak_mat_tmp43*(weak_mat_tmp344 + weak_mat_tmp357)) + C10*(weak_mat_tmp15 + s_t(4)*weak_mat_tmp165*weak_mat_tmp364 + weak_mat_tmp177*weak_mat_tmp365)) + weak_mat_tmp174*weak_mat_tmp363);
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

extern "C" int mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa_team(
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
    const real_t C01,
    const real_t C10,
    const real_t K,
    const real_t iso_relaxation_gamma,
    const void *const RSTR iso_history,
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
        return mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, points, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz);
    }
    case (int)sizeof(float): {
        return mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, points, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa(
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
    const real_t C01,
    const real_t C10,
    const real_t K,
    const real_t iso_relaxation_gamma,
    const void *const RSTR iso_history,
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
      return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = mooney_rivlin_prony_tet4_apply_packed_two_pass_i_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, points, C01, C10, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz);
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
static SFEM_INLINE int mooney_rivlin_prony_tet4_apply_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
          const int ne = n_filled;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[0] * NC + 1) * VS, pk_h + (at[0] * NC + 2) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[1] * NC + 1) * VS, pk_h + (at[1] * NC + 2) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[2] * NC + 1) * VS, pk_h + (at[2] * NC + 2) * VS, pk_h + (at[3] * NC + 0) * VS, pk_h + (at[3] * NC + 1) * VS, pk_h + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[0] * NC + 1) * VS, pk_out + (at[0] * NC + 2) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[1] * NC + 1) * VS, pk_out + (at[1] * NC + 2) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[2] * NC + 1) * VS, pk_out + (at[2] * NC + 2) * VS, pk_out + (at[3] * NC + 0) * VS, pk_out + (at[3] * NC + 1) * VS, pk_out + (at[3] * NC + 2) * VS};
          mooney_rivlin_prony_d3_simplex_tet4_apply_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bh_streams, bout_streams);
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

extern "C" int mooney_rivlin_prony_tet4_apply_a_msoa_team(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
        return sfem::codegen::mooney_rivlin_prony_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, element_begin, element_end, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, h_stride, (const double *)hx, (const double *)hy, (const double *)hz, out_stride, (double *)outx, (double *)outy, (double *)outz, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::mooney_rivlin_prony_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, element_begin, element_end, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, h_stride, (const float *)hx, (const float *)hy, (const float *)hz, out_stride, (float *)outx, (float *)outy, (float *)outz, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int mooney_rivlin_prony_tet4_apply_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
      return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_apply_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = mooney_rivlin_prony_tet4_apply_a_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, sharing_threads, shared_nodes);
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
static SFEM_INLINE int mooney_rivlin_prony_tet4_hessian_diag_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
          const int ne = n_filled;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS};
          mooney_rivlin_prony_d3_simplex_tet4_hessian_diag_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bout_streams);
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

extern "C" int mooney_rivlin_prony_tet4_hessian_diag_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
        return sfem::codegen::mooney_rivlin_prony_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 3, (double *)values + 0, (double *)values + 1, (double *)values + 2, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::mooney_rivlin_prony_tet4_hessian_diag_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 3, (float *)values + 0, (float *)values + 1, (float *)values + 2, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int mooney_rivlin_prony_tet4_hessian_block_diag_sym_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_jacs,
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
          const int ne = n_filled;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[0] * NC + 1) * VS, pk_u + (at[0] * NC + 2) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[1] * NC + 1) * VS, pk_u + (at[1] * NC + 2) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[2] * NC + 1) * VS, pk_u + (at[2] * NC + 2) * VS, pk_u + (at[3] * NC + 0) * VS, pk_u + (at[3] * NC + 1) * VS, pk_u + (at[3] * NC + 2) * VS};
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[0] * NO + 1) * VS, pk_out + (at[0] * NO + 2) * VS, pk_out + (at[0] * NO + 3) * VS, pk_out + (at[0] * NO + 4) * VS, pk_out + (at[0] * NO + 5) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[1] * NO + 1) * VS, pk_out + (at[1] * NO + 2) * VS, pk_out + (at[1] * NO + 3) * VS, pk_out + (at[1] * NO + 4) * VS, pk_out + (at[1] * NO + 5) * VS, pk_out + (at[2] * NO + 0) * VS, pk_out + (at[2] * NO + 1) * VS, pk_out + (at[2] * NO + 2) * VS, pk_out + (at[2] * NO + 3) * VS, pk_out + (at[2] * NO + 4) * VS, pk_out + (at[2] * NO + 5) * VS, pk_out + (at[3] * NO + 0) * VS, pk_out + (at[3] * NO + 1) * VS, pk_out + (at[3] * NO + 2) * VS, pk_out + (at[3] * NO + 3) * VS, pk_out + (at[3] * NO + 4) * VS, pk_out + (at[3] * NO + 5) * VS};
          mooney_rivlin_prony_d3_simplex_tet4_hessian_block_diag_sym_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bout_streams);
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

extern "C" int mooney_rivlin_prony_tet4_hessian_block_diag_sym_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
        return sfem::codegen::mooney_rivlin_prony_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, 6, (double *)values + 0, (double *)values + 1, (double *)values + 2, (double *)values + 3, (double *)values + 4, (double *)values + 5, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[10] = {g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0};
        return sfem::codegen::mooney_rivlin_prony_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, 6, (float *)values + 0, (float *)values + 1, (float *)values + 2, (float *)values + 3, (float *)values + 4, (float *)values + 5, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static SFEM_INLINE void mooney_rivlin_prony_tet4_hessian_a_msoa_find_cols(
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
static SFEM_INLINE void mooney_rivlin_prony_tet4_hessian_a_msoa_scatter_bsr(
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
    mooney_rivlin_prony_tet4_hessian_a_msoa_find_cols(ev, cols, lenrow, ks);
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
static SFEM_INLINE void mooney_rivlin_prony_tet4_hessian_a_msoa_scatter_block_diag_sym(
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
static int mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl(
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
    const s_t C01,
    const s_t C10,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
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
      mooney_rivlin_prony_d3_simplex_direct_hessian_reference_element_matrix<s_t, NQ, NS, PROJECT>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, projected_grad_ref_x, projected_grad_ref_y, projected_grad_ref_z, projected_q_weight, C01, C10, K, iso_relaxation_gamma, iso_history + element, nelements, bu_data, element_matrix);
    } else {
      mooney_rivlin_prony_d3_simplex_tet4_direct_hessian_element_matrix<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, K, iso_relaxation_gamma, iso_history + element, nelements, bu_data, element_matrix);
    }

    if constexpr (FORMAT == 1) {
      mooney_rivlin_prony_tet4_hessian_a_msoa_scatter_bsr(ev, element_matrix, owned, rowptr, colidx, values);
    } else if constexpr (FORMAT == 6) {
      mooney_rivlin_prony_tet4_hessian_a_msoa_scatter_block_diag_sym(ev, element_matrix, values);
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

extern "C" int mooney_rivlin_prony_tet4_hessian_bsr_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
            return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 1>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        case (int)sizeof(float): {
            return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<double, float, geom_t, 1>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 1>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("mooney_rivlin_prony_tet4_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int mooney_rivlin_prony_tet4_hessian_bsr_psd_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
            return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 1, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        case (int)sizeof(float): {
            return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<double, float, geom_t, 1, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 1, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("mooney_rivlin_prony_tet4_hessian_bsr_psd_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int mooney_rivlin_prony_tet4_hessian_block_diag_sym_psd_a_msoa(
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
        const real_t C01,
        const real_t C10,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz,
        void *const RSTR values
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 6, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, nullptr, nullptr, (double *)values, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }
    case (int)sizeof(float): {
        return sfem::codegen::mooney_rivlin_prony_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 6, true>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, nullptr, nullptr, (float *)values, nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_hessian_block_diag_sym_psd_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics mooney_rivlin_prony_tet4_quadrature_output_soa_diagnostics_data = {
  "mooney_rivlin_prony_tet4_quadrature_output_soa",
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
  6,
  6,
  0,
  0,
  {168, 229, 3, 0, 1, 0, 0, 0},
  {168, 229, 3, 0, 1, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *mooney_rivlin_prony_tet4_quadrature_output_soa_diagnostics(void) {
  return &sfem::codegen::mooney_rivlin_prony_tet4_quadrature_output_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t, typename g_t, int VS>
static SFEM_INLINE int mooney_rivlin_prony_tet4_quadrature_output_a_msoa_impl(
        const ptrdiff_t nelements,
        const ptrdiff_t,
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
        const s_t C01,
        const s_t C10,
        s_t *const RSTR iso_stress,
        const ptrdiff_t u_stride,
        const s_t *const RSTR ux,
        const s_t *const RSTR uy,
        const s_t *const RSTR uz
) {
  static constexpr int NC = 3;
  static constexpr int NS = 4;

#pragma omp parallel for schedule(static)
  for (ptrdiff_t evb = 0; evb < nelements; evb += VS) {
    const int ne = (int)MIN((ptrdiff_t)VS, nelements - evb);
    idx_t ev[VS * NS];
    s_t bu_data[NS * NC][VS];

    for (int element_node = 0; element_node < NS; ++element_node) {
      const idx_t *const RSTR element_shape = elements[element_node] + evb;
      idx_t *const RSTR ev_node = &ev[element_node * VS];
      #pragma omp simd
      for (int lane = 0; lane < ne; ++lane) {
        ev_node[lane] = element_shape[lane];
      }
    }
    const s_t *const u_components[NC] = {ux, uy, uz};

    for (int shape = 0; shape < NS; ++shape) {
      const idx_t *const RSTR ev_shape = &ev[shape * VS];
      for (int d = 0; d < NC; ++d) {
        s_t *const RSTR bu_row = bu_data[shape * NC + d];
        #pragma omp simd
        for (int lane = 0; lane < ne; ++lane) {
          const idx_t node = ev_shape[lane];
          bu_row[lane] = u_components[d][node * u_stride];
        }
      }
    }

    const s_t *bu_streams[NS * NC];
    for (int stream = 0; stream < NS * NC; ++stream) {
      bu_streams[stream] = bu_data[stream];
    }
    s_t badj0_data[VS];
    const s_t *const badj0 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj0 + evb, badj0_data, std::is_same<g_t, s_t>());
    s_t badj1_data[VS];
    const s_t *const badj1 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj1 + evb, badj1_data, std::is_same<g_t, s_t>());
    s_t badj2_data[VS];
    const s_t *const badj2 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj2 + evb, badj2_data, std::is_same<g_t, s_t>());
    s_t badj3_data[VS];
    const s_t *const badj3 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj3 + evb, badj3_data, std::is_same<g_t, s_t>());
    s_t badj4_data[VS];
    const s_t *const badj4 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj4 + evb, badj4_data, std::is_same<g_t, s_t>());
    s_t badj5_data[VS];
    const s_t *const badj5 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj5 + evb, badj5_data, std::is_same<g_t, s_t>());
    s_t badj6_data[VS];
    const s_t *const badj6 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj6 + evb, badj6_data, std::is_same<g_t, s_t>());
    s_t badj7_data[VS];
    const s_t *const badj7 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj7 + evb, badj7_data, std::is_same<g_t, s_t>());
    s_t badj8_data[VS];
    const s_t *const badj8 = ageom_stream<s_t, g_t, VS>(
        ne, g_adj8 + evb, badj8_data, std::is_same<g_t, s_t>());
    s_t bdet0_data[VS];
    const s_t *const bdet0 = ageom_stream<s_t, g_t, VS>(
        ne, g_det0 + evb, bdet0_data, std::is_same<g_t, s_t>());

    mooney_rivlin_prony_d3_simplex_tet4_quadrature_output_block<s_t, NS, VS>(ne, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, C01, C10, iso_stress + evb, nelements, bu_streams);

  }

  return SFEM_SUCCESS;
}

} // namespace codegen
} // namespace sfem

extern "C" int mooney_rivlin_prony_tet4_quadrature_output_a_msoa(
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
        const real_t C01,
        const real_t C10,
        void *const RSTR iso_stress,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const void *const RSTR uz
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::mooney_rivlin_prony_tet4_quadrature_output_a_msoa_impl<double, geom_t, 16>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, (double *)iso_stress, u_stride, (const double *)ux, (const double *)uy, (const double *)uz);
    }
    case (int)sizeof(float): {
        return sfem::codegen::mooney_rivlin_prony_tet4_quadrature_output_a_msoa_impl<float, geom_t, 16>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, C01, C10, (float *)iso_stress, u_stride, (const float *)ux, (const float *)uy, (const float *)uz);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("mooney_rivlin_prony_tet4_quadrature_output_a_msoa", -1, (int)scalar_bytes);
}
