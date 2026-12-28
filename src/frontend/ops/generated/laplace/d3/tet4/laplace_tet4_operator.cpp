#include <cstdio>
#include <type_traits>
#include "laplace_d3_simplex_local.hpp"
#include "laplace_d3_simplex_hessian.hpp"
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

static const KernelDiagnostics laplace_tet4_objective_soa_diagnostics_data = {
  "laplace_tet4_objective_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  1,
  4,
  0,
  0,
  0,
  1,
  1,
  {28, 41, 0, 0, 0, 0, 0, 0},
  {28, 41, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *laplace_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int laplace_tet4_objective_steps_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const int nsteps,
    const s_t *const RSTR steps,
    s_t *const RSTR value
) {
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux};
    const int n_along = nsteps == 1 && steps[0] == s_t(0) ? 0 : VS;
    s_t *const RSTR pk_h = n_along ? sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)n_macro_nodes * VS) : pk_u;
    const s_t *const h_components[NC] = {hx};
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

      s_t of_macro[6][VS];
      for (int k = 0; k < 6; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[6][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        const s_t *const RSTR bgeom_metric3 = of_shape[3];
        const s_t *const RSTR bgeom_metric4 = of_shape[4];
        const s_t *const RSTR bgeom_metric5 = of_shape[5];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[3] * NC + 0) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[3] * NC + 0) * VS};
          laplace_d3_simplex_tet4_affine_objective_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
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

extern "C" int laplace_tet4_objective_steps_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const int nsteps,
    const void *const RSTR steps,
    void *const RSTR value
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_mets, kappa, u_stride, (const double *)ux, h_stride, (const double *)hx, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        return sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_mets, kappa, u_stride, (const float *)ux, h_stride, (const float *)hx, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_objective_steps_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const geom_t *const RSTR g_met3,
        const geom_t *const RSTR g_met4,
        const geom_t *const RSTR g_met5,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const int nsteps,
        const void *const RSTR steps,
        void *const RSTR value
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const double *)ux, h_stride, (const double *)hx, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const float *)ux, h_stride, (const float *)hx, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_objective_steps_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics laplace_tet4_gradient_soa_diagnostics_data = {
  "laplace_tet4_gradient_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  1,
  4,
  0,
  0,
  0,
  4,
  4,
  {19, 15, 0, 0, 0, 0, 0, 0},
  {19, 15, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *laplace_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tet4_gradient_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int laplace_tet4_gradient_packed_a_msoa_impl(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx
) {
  static constexpr int NC = 1;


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
      const s_t *const u_components[NC] = {ux};
      s_t *const out_components[NC] = {outx};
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

      for (ptrdiff_t element = e_start; element < e_end; ++element) {
        const uint16_t ev0 = elements[0][element];
        const uint16_t ev1 = elements[1][element];
        const uint16_t ev2 = elements[2][element];
        const uint16_t ev3 = elements[3][element];
        const s_t u0 = pk_u[ev0];
        const s_t u1 = pk_u[ev1];
        const s_t u2 = pk_u[ev2];
        const s_t u3 = pk_u[ev3];
        const s_t fff0 = kappa * s_t(g_met0[element]);
        const s_t fff1 = kappa * s_t(g_met1[element]);
        const s_t fff2 = kappa * s_t(g_met2[element]);
        const s_t fff3 = kappa * s_t(g_met3[element]);
        const s_t fff4 = kappa * s_t(g_met4[element]);
        const s_t fff5 = kappa * s_t(g_met5[element]);
        const s_t t0 = -u0 + u1;
        const s_t t1 = -u0 + u2;
        const s_t t2 = -u0 + u3;
        const s_t t3 = fff0*t0 + fff1*t1 + fff2*t2;
        const s_t t4 = fff1*t0 + fff3*t1 + fff4*t2;
        const s_t t5 = fff2*t0 + fff4*t1 + fff5*t2;
        const s_t e0 = -t3 - t4 - t5;
        pk_out[ev0] += e0;
        const s_t e1 = t3;
        pk_out[ev1] += e1;
        const s_t e2 = t4;
        pk_out[ev2] += e2;
        const s_t e3 = t5;
        pk_out[ev3] += e3;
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

extern "C" int laplace_tet4_gradient_packed_a_msoa(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const ptrdiff_t out_stride,
    void *const RSTR outx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return laplace_tet4_gradient_packed_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, (const double *)ux, out_stride, (double *)outx);
    }
    case (int)sizeof(float): {
        return laplace_tet4_gradient_packed_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, (const float *)ux, out_stride, (float *)outx);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_gradient_packed_a_msoa", -1, (int)scalar_bytes);
}

template <typename s_t>
static SFEM_INLINE int laplace_tet4_gradient_packed_two_pass_a_msoa_impl(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx
) {
  static constexpr int NC = 1;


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
      const s_t *const u_components[NC] = {ux};
      s_t *const out_components[NC] = {outx};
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

      for (ptrdiff_t element = e_start; element < e_end; ++element) {
        const uint16_t ev0 = elements[0][element];
        const uint16_t ev1 = elements[1][element];
        const uint16_t ev2 = elements[2][element];
        const uint16_t ev3 = elements[3][element];
        const s_t u0 = pk_u[ev0];
        const s_t u1 = pk_u[ev1];
        const s_t u2 = pk_u[ev2];
        const s_t u3 = pk_u[ev3];
        const s_t fff0 = kappa * s_t(g_met0[element]);
        const s_t fff1 = kappa * s_t(g_met1[element]);
        const s_t fff2 = kappa * s_t(g_met2[element]);
        const s_t fff3 = kappa * s_t(g_met3[element]);
        const s_t fff4 = kappa * s_t(g_met4[element]);
        const s_t fff5 = kappa * s_t(g_met5[element]);
        const s_t t0 = -u0 + u1;
        const s_t t1 = -u0 + u2;
        const s_t t2 = -u0 + u3;
        const s_t t3 = fff0*t0 + fff1*t1 + fff2*t2;
        const s_t t4 = fff1*t0 + fff3*t1 + fff4*t2;
        const s_t t5 = fff2*t0 + fff4*t1 + fff5*t2;
        const s_t e0 = -t3 - t4 - t5;
        pk_out[ev0] += e0;
        const s_t e1 = t3;
        pk_out[ev1] += e1;
        const s_t e2 = t4;
        pk_out[ev2] += e2;
        const s_t e3 = t5;
        pk_out[ev3] += e3;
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

  s_t *const out_components[NC] = {outx};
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

extern "C" int laplace_tet4_gradient_packed_two_pass_a_msoa(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const ptrdiff_t out_stride,
    void *const RSTR outx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return laplace_tet4_gradient_packed_two_pass_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, (const double *)ux, out_stride, (double *)outx);
    }
    case (int)sizeof(float): {
        return laplace_tet4_gradient_packed_two_pass_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, (const float *)ux, out_stride, (float *)outx);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_gradient_packed_two_pass_a_msoa", -1, (int)scalar_bytes);
}

} // namespace codegen
} // namespace sfem


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int laplace_tet4_gradient_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

#pragma omp parallel
  {
    s_t *const RSTR pk_u = sfem::codegen::thread_scratch<s_t>(1, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const u_components[NC] = {ux};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NC] = {outx};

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

      s_t of_macro[6][VS];
      for (int k = 0; k < 6; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[6][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        const s_t *const RSTR bgeom_metric3 = of_shape[3];
        const s_t *const RSTR bgeom_metric4 = of_shape[4];
        const s_t *const RSTR bgeom_metric5 = of_shape[5];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[2] * NC + 0) * VS, pk_u + (at[3] * NC + 0) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[3] * NC + 0) * VS};
          laplace_d3_simplex_tet4_affine_gradient_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bu_streams, bout_streams);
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

extern "C" int laplace_tet4_gradient_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const real_t kappa,
    const ptrdiff_t u_stride,
    const void *const RSTR ux,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::laplace_tet4_gradient_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_mets, kappa, u_stride, (const double *)ux, out_stride, (double *)outx, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::laplace_tet4_gradient_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_mets, kappa, u_stride, (const float *)ux, out_stride, (float *)outx, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_gradient_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const geom_t *const RSTR g_met3,
        const geom_t *const RSTR g_met4,
        const geom_t *const RSTR g_met5,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const double *)ux, out_stride, (double *)outx, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const float *)ux, out_stride, (float *)outx, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics laplace_tet4_apply_soa_diagnostics_data = {
  "laplace_tet4_apply_soa",
  "TET4",
  3,
  1,
  4,
  16,
  1,
  10,
  12,
  1,
  1,
  0,
  4,
  0,
  0,
  4,
  4,
  {19, 15, 0, 0, 0, 0, 0, 0},
  {19, 15, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *laplace_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tet4_apply_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t>
static SFEM_INLINE int laplace_tet4_apply_packed_a_msoa_impl(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const s_t kappa,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx
) {
  static constexpr int NC = 1;


  {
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
      const s_t *const h_components[NC] = {hx};
      s_t *const out_components[NC] = {outx};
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

      for (ptrdiff_t element = e_start; element < e_end; ++element) {
        const uint16_t ev0 = elements[0][element];
        const uint16_t ev1 = elements[1][element];
        const uint16_t ev2 = elements[2][element];
        const uint16_t ev3 = elements[3][element];
        const s_t u0 = pk_h[ev0];
        const s_t u1 = pk_h[ev1];
        const s_t u2 = pk_h[ev2];
        const s_t u3 = pk_h[ev3];
        const s_t fff0 = kappa * s_t(g_met0[element]);
        const s_t fff1 = kappa * s_t(g_met1[element]);
        const s_t fff2 = kappa * s_t(g_met2[element]);
        const s_t fff3 = kappa * s_t(g_met3[element]);
        const s_t fff4 = kappa * s_t(g_met4[element]);
        const s_t fff5 = kappa * s_t(g_met5[element]);
        const s_t t0 = -u0 + u1;
        const s_t t1 = -u0 + u2;
        const s_t t2 = -u0 + u3;
        const s_t t3 = fff0*t0 + fff1*t1 + fff2*t2;
        const s_t t4 = fff1*t0 + fff3*t1 + fff4*t2;
        const s_t t5 = fff2*t0 + fff4*t1 + fff5*t2;
        const s_t e0 = -t3 - t4 - t5;
        pk_out[ev0] += e0;
        const s_t e1 = t3;
        pk_out[ev1] += e1;
        const s_t e2 = t4;
        pk_out[ev2] += e2;
        const s_t e3 = t5;
        pk_out[ev3] += e3;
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

extern "C" int laplace_tet4_apply_packed_a_msoa_team(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const real_t kappa,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const ptrdiff_t out_stride,
    void *const RSTR outx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return laplace_tet4_apply_packed_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, (const double *)hx, out_stride, (double *)outx);
    }
    case (int)sizeof(float): {
        return laplace_tet4_apply_packed_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, (const float *)hx, out_stride, (float *)outx);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_packed_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_apply_packed_a_msoa(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const real_t kappa,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const ptrdiff_t out_stride,
    void *const RSTR outx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_packed_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = laplace_tet4_apply_packed_a_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, hx, out_stride, outx);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

template <typename s_t>
static SFEM_INLINE int laplace_tet4_apply_packed_two_pass_a_msoa_impl(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const s_t kappa,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx
) {
  static constexpr int NC = 1;


  {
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
      const s_t *const h_components[NC] = {hx};
      s_t *const out_components[NC] = {outx};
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

      for (ptrdiff_t element = e_start; element < e_end; ++element) {
        const uint16_t ev0 = elements[0][element];
        const uint16_t ev1 = elements[1][element];
        const uint16_t ev2 = elements[2][element];
        const uint16_t ev3 = elements[3][element];
        const s_t u0 = pk_h[ev0];
        const s_t u1 = pk_h[ev1];
        const s_t u2 = pk_h[ev2];
        const s_t u3 = pk_h[ev3];
        const s_t fff0 = kappa * s_t(g_met0[element]);
        const s_t fff1 = kappa * s_t(g_met1[element]);
        const s_t fff2 = kappa * s_t(g_met2[element]);
        const s_t fff3 = kappa * s_t(g_met3[element]);
        const s_t fff4 = kappa * s_t(g_met4[element]);
        const s_t fff5 = kappa * s_t(g_met5[element]);
        const s_t t0 = -u0 + u1;
        const s_t t1 = -u0 + u2;
        const s_t t2 = -u0 + u3;
        const s_t t3 = fff0*t0 + fff1*t1 + fff2*t2;
        const s_t t4 = fff1*t0 + fff3*t1 + fff4*t2;
        const s_t t5 = fff2*t0 + fff4*t1 + fff5*t2;
        const s_t e0 = -t3 - t4 - t5;
        pk_out[ev0] += e0;
        const s_t e1 = t3;
        pk_out[ev1] += e1;
        const s_t e2 = t4;
        pk_out[ev2] += e2;
        const s_t e3 = t5;
        pk_out[ev3] += e3;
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

  s_t *const out_components[NC] = {outx};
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

extern "C" int laplace_tet4_apply_packed_two_pass_a_msoa_team(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const real_t kappa,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const ptrdiff_t out_stride,
    void *const RSTR outx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return laplace_tet4_apply_packed_two_pass_a_msoa_impl<double>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (double *)ghost_buf, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, (const double *)hx, out_stride, (double *)outx);
    }
    case (int)sizeof(float): {
        return laplace_tet4_apply_packed_two_pass_a_msoa_impl<float>(n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, (float *)ghost_buf, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, (const float *)hx, out_stride, (float *)outx);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_packed_two_pass_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_apply_packed_two_pass_a_msoa(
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
    const geom_t *const RSTR g_met0,
    const geom_t *const RSTR g_met1,
    const geom_t *const RSTR g_met2,
    const geom_t *const RSTR g_met3,
    const geom_t *const RSTR g_met4,
    const geom_t *const RSTR g_met5,
    const real_t kappa,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const ptrdiff_t out_stride,
    void *const RSTR outx
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_packed_two_pass_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = laplace_tet4_apply_packed_two_pass_a_msoa_team(scalar_bytes, n_packs, n_elements_per_pack, nelements, nnodes, max_nodes_per_pack, elements, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, n_ghost_entries, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, hx, out_stride, outx);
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
static SFEM_INLINE int laplace_tet4_apply_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const s_t kappa,
    const ptrdiff_t h_stride,
    const s_t *const RSTR hx,
    const ptrdiff_t out_stride,
    s_t *const RSTR outx,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

  {
    s_t *const RSTR pk_h = sfem::codegen::thread_scratch<s_t>(2, (size_t)NC * (size_t)n_macro_nodes * VS);
    const s_t *const h_components[NC] = {hx};
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NC * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NC] = {outx};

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

      s_t of_macro[6][VS];
      for (int k = 0; k < 6; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[6][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        const s_t *const RSTR bgeom_metric3 = of_shape[3];
        const s_t *const RSTR bgeom_metric4 = of_shape[4];
        const s_t *const RSTR bgeom_metric5 = of_shape[5];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[2] * NC + 0) * VS, pk_h + (at[3] * NC + 0) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[2] * NC + 0) * VS, pk_out + (at[3] * NC + 0) * VS};
          laplace_d3_simplex_tet4_affine_apply_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bh_streams, bout_streams);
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

extern "C" int laplace_tet4_apply_macro_a_msoa_team(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t element_begin,
    const ptrdiff_t element_end,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const real_t kappa,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::laplace_tet4_apply_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, element_begin, element_end, nnodes, macro_elements, g_mets, kappa, h_stride, (const double *)hx, out_stride, (double *)outx, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::laplace_tet4_apply_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, element_begin, element_end, nnodes, macro_elements, g_mets, kappa, h_stride, (const float *)hx, out_stride, (float *)outx, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_apply_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const real_t kappa,
    const ptrdiff_t h_stride,
    const void *const RSTR hx,
    const ptrdiff_t out_stride,
    void *const RSTR outx,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = laplace_tet4_apply_macro_a_msoa_team(scalar_bytes, level, nelements, 0, nelements, nnodes, macro_elements, g_mets, kappa, h_stride, hx, out_stride, outx, sharing_threads, shared_nodes);
    if (err != SFEM_SUCCESS) {
#pragma omp atomic write
      ret = err;
    }
  }
  return ret;
}

extern "C" int laplace_tet4_apply_a_msoa_team(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const geom_t *const RSTR g_met3,
        const geom_t *const RSTR g_met4,
        const geom_t *const RSTR g_met5,
        const real_t kappa,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, element_begin, element_end, nnodes, elements, geometry, kappa, h_stride, (const double *)hx, out_stride, (double *)outx, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_apply_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, element_begin, element_end, nnodes, elements, geometry, kappa, h_stride, (const float *)hx, out_stride, (float *)outx, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_apply_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const geom_t *const RSTR g_met3,
        const geom_t *const RSTR g_met4,
        const geom_t *const RSTR g_met5,
        const real_t kappa,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double):
    case (int)sizeof(float):
      break;
    default:
      return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = laplace_tet4_apply_a_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, hx, out_stride, outx, sharing_threads, shared_nodes);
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
static SFEM_INLINE int laplace_tet4_hessian_block_diag_sym_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const s_t kappa,
    const ptrdiff_t out_stride,
    s_t *const RSTR out0,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  static constexpr int NO = 1;
  static constexpr int NS = 4;
  static constexpr int VS = Lattice::BLOCK_BYTES / (int)sizeof(s_t);
  const int n_macro_nodes = Lattice::n_nodes(level);

#pragma omp parallel
  {
    s_t *const RSTR pk_out = sfem::codegen::thread_scratch<s_t>(3, (size_t)NO * (size_t)n_macro_nodes * VS);
    s_t *const out_components[NO] = {out0};

    const sfem::codegen::ElementShare share(0, nelements, sharing_threads, shared_nodes);
    for (ptrdiff_t evb = share.begin; evb < share.end; evb += VS) {
      const int n_filled = (int)MIN((ptrdiff_t)VS, share.end - evb);
      for (int k = 0; k < n_macro_nodes; ++k) {
        for (int i = 0; i < NO * VS; ++i) pk_out[k * NO * VS + i] = s_t(0);
      }

      s_t of_macro[6][VS];
      for (int k = 0; k < 6; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[6][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        const s_t *const RSTR bgeom_metric3 = of_shape[3];
        const s_t *const RSTR bgeom_metric4 = of_shape[4];
        const s_t *const RSTR bgeom_metric5 = of_shape[5];
        s_t of_element[NS * NO * VS] = {};
        const int ne = VS;
        s_t *bout_streams[NS * NO] = {of_element + (0 * NO + 0) * VS, of_element + (1 * NO + 0) * VS, of_element + (2 * NO + 0) * VS, of_element + (3 * NO + 0) * VS};
        laplace_d3_simplex_tet4_affine_hessian_block_diag_sym_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bout_streams);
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

extern "C" int laplace_tet4_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const real_t kappa,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    const int sharing_threads,
    const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double>(level, nelements, nnodes, macro_elements, g_mets, kappa, out_stride, (double *)out0, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        return sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float>(level, nelements, nnodes, macro_elements, g_mets, kappa, out_stride, (float *)out0, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tet4_hessian_block_diag_sym_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const geom_t *const RSTR g_met3,
        const geom_t *const RSTR g_met4,
        const geom_t *const RSTR g_met5,
        const real_t kappa,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double>(1, nelements, nnodes, elements, geometry, kappa, 1, (double *)values + 0, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
        return sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float>(1, nelements, nnodes, elements, geometry, kappa, 1, (float *)values + 0, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, typename v_t>
static int laplace_tet4_hessian_bsr_macro_a_msoa_impl(
    const int level,
    const ptrdiff_t,
    const ptrdiff_t nnodes,
    idx_t **const RSTR elements,
    const geom_t *const *const RSTR g_mets,
    const s_t kappa,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values,
    const count_t *const RSTR n2e_ptr,
    const element_idx_t *const RSTR n2e_idx) {
  return assemble_affine_bsr<Lattice, 1, 6, s_t, v_t>(
      level, nnodes, elements, g_mets, rowptr, colidx, values, n2e_ptr, n2e_idx,
      [&](const s_t (&g)[6][1], s_t *const RSTR element_matrix) {
        laplace_d3_simplex_tet4_affine_element_matrix<s_t, Lattice::NS>(g[0][0], g[1][0], g[2][0], g[3][0], g[4][0], g[5][0], kappa, element_matrix);
      });
}

}  // namespace codegen
}  // namespace sfem

extern "C" int laplace_tet4_hessian_bsr_macro_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const int level,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR macro_elements,
        const geom_t *const *const RSTR g_mets,
        const real_t kappa,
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
            return sfem::codegen::laplace_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double, double>(level, nelements, nnodes, macro_elements, g_mets, kappa, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx);
        }
        case (int)sizeof(float): {
            return sfem::codegen::laplace_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, double, float>(level, nelements, nnodes, macro_elements, g_mets, kappa, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::codegen::laplace_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::MacroTetrahedron, float, float>(level, nelements, nnodes, macro_elements, g_mets, kappa, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("laplace_tet4_hessian_bsr_macro_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int laplace_tet4_hessian_bsr_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const geom_t *const RSTR g_met3,
        const geom_t *const RSTR g_met4,
        const geom_t *const RSTR g_met5,
        const real_t kappa,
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
            const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
            return sfem::codegen::laplace_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double, double>(1, nelements, nnodes, elements, geometry, kappa, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx);
        }
        case (int)sizeof(float): {
            const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
            return sfem::codegen::laplace_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<4>, double, float>(1, nelements, nnodes, elements, geometry, kappa, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            const geom_t *geometry[6] = {g_met0, g_met1, g_met2, g_met3, g_met4, g_met5};
            return sfem::codegen::laplace_tet4_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<4>, float, float>(1, nelements, nnodes, elements, geometry, kappa, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("laplace_tet4_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}
