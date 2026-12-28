#include <cstdio>
#include <type_traits>
#include "laplace_d2_simplex_local.hpp"
#include "laplace_d2_simplex_hessian.hpp"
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

static const KernelDiagnostics laplace_tri3_objective_soa_diagnostics_data = {
  "laplace_tri3_objective_soa",
  "TRI3",
  2,
  1,
  3,
  16,
  1,
  5,
  6,
  1,
  1,
  3,
  0,
  0,
  0,
  1,
  1,
  {15, 23, 0, 0, 0, 0, 0, 0},
  {15, 23, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *laplace_tri3_objective_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tri3_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int laplace_tri3_objective_steps_macro_a_msoa_impl(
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
  static constexpr int NS = 3;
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

      s_t of_macro[3][VS];
      for (int k = 0; k < 3; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[3][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[2] * NC + 0) * VS};
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[2] * NC + 0) * VS};
          laplace_d2_simplex_tri3_affine_objective_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, kappa, bu_streams, bh_streams, nsteps, steps, VS, pk_value);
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

extern "C" int laplace_tri3_objective_steps_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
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
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<3>, double>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const double *)ux, h_stride, (const double *)hx, nsteps, (const double *)steps, (double *)value);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_objective_steps_macro_a_msoa_impl<sfem::codegen::OneElement<3>, float>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const float *)ux, h_stride, (const float *)hx, nsteps, (const float *)steps, (float *)value);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tri3_objective_steps_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics laplace_tri3_gradient_soa_diagnostics_data = {
  "laplace_tri3_gradient_soa",
  "TRI3",
  2,
  1,
  3,
  16,
  1,
  5,
  6,
  1,
  1,
  3,
  0,
  0,
  0,
  3,
  3,
  {11, 7, 0, 0, 0, 0, 0, 0},
  {11, 7, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *laplace_tri3_gradient_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tri3_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int laplace_tri3_gradient_macro_a_msoa_impl(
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
  static constexpr int NS = 3;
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

      s_t of_macro[3][VS];
      for (int k = 0; k < 3; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[3][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bu_streams[NS * NC] = {pk_u + (at[0] * NC + 0) * VS, pk_u + (at[1] * NC + 0) * VS, pk_u + (at[2] * NC + 0) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[2] * NC + 0) * VS};
          laplace_d2_simplex_tri3_affine_gradient_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, kappa, bu_streams, bout_streams);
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

extern "C" int laplace_tri3_gradient_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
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
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<3>, double>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const double *)ux, out_stride, (double *)outx, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_gradient_macro_a_msoa_impl<sfem::codegen::OneElement<3>, float>(1, nelements, nnodes, elements, geometry, kappa, u_stride, (const float *)ux, out_stride, (float *)outx, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tri3_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics laplace_tri3_apply_soa_diagnostics_data = {
  "laplace_tri3_apply_soa",
  "TRI3",
  2,
  1,
  3,
  16,
  1,
  5,
  6,
  1,
  1,
  0,
  3,
  0,
  0,
  3,
  3,
  {11, 7, 0, 0, 0, 0, 0, 0},
  {11, 7, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *laplace_tri3_apply_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tri3_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
static SFEM_INLINE int laplace_tri3_apply_macro_a_msoa_impl(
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
  static constexpr int NS = 3;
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

      s_t of_macro[3][VS];
      for (int k = 0; k < 3; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[3][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          const s_t *bh_streams[NS * NC] = {pk_h + (at[0] * NC + 0) * VS, pk_h + (at[1] * NC + 0) * VS, pk_h + (at[2] * NC + 0) * VS};
          s_t *bout_streams[NS * NC] = {pk_out + (at[0] * NC + 0) * VS, pk_out + (at[1] * NC + 0) * VS, pk_out + (at[2] * NC + 0) * VS};
          laplace_d2_simplex_tri3_affine_apply_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, kappa, bh_streams, bout_streams);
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

extern "C" int laplace_tri3_apply_a_msoa_team(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t element_begin,
        const ptrdiff_t element_end,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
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
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_apply_macro_a_msoa_impl<sfem::codegen::OneElement<3>, double>(1, nelements, element_begin, element_end, nnodes, elements, geometry, kappa, h_stride, (const double *)hx, out_stride, (double *)outx, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_apply_macro_a_msoa_impl<sfem::codegen::OneElement<3>, float>(1, nelements, element_begin, element_end, nnodes, elements, geometry, kappa, h_stride, (const float *)hx, out_stride, (float *)outx, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tri3_apply_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int laplace_tri3_apply_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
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
      return sfem::codegen::unsupported_dispatch("laplace_tri3_apply_a_msoa", -1, (int)scalar_bytes);
  }
  int ret = SFEM_SUCCESS;
#pragma omp parallel
  {
    const int err = laplace_tri3_apply_a_msoa_team(scalar_bytes, nelements, 0, nelements, nnodes, elements, g_met0, g_met1, g_met2, kappa, h_stride, hx, out_stride, outx, sharing_threads, shared_nodes);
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
static SFEM_INLINE int laplace_tri3_hessian_block_diag_sym_macro_a_msoa_impl(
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
  static constexpr int NS = 3;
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

      s_t of_macro[3][VS];
      for (int k = 0; k < 3; ++k) {
        geom_t repeated[VS];
        const geom_t *const RSTR from = sfem::codegen::whole_block<VS>(g_mets[k] + evb, n_filled, repeated);
        #pragma omp simd
        for (int lane = 0; lane < VS; ++lane) {
          of_macro[k][lane] = s_t(from[lane]);
        }
      }
      Lattice::shapes(level, [&](const auto shape) {
        s_t of_other[3][VS];
        const auto &of_shape = Lattice::geometry(shape, of_macro, of_other);
        const s_t *const RSTR bgeom_metric0 = of_shape[0];
        const s_t *const RSTR bgeom_metric1 = of_shape[1];
        const s_t *const RSTR bgeom_metric2 = of_shape[2];
        Lattice::elements(level, shape, [&](const int *const RSTR at) {
          const int ne = VS;
          s_t *bout_streams[NS * NO] = {pk_out + (at[0] * NO + 0) * VS, pk_out + (at[1] * NO + 0) * VS, pk_out + (at[2] * NO + 0) * VS};
          laplace_d2_simplex_tri3_affine_hessian_block_diag_sym_block<s_t, NS, VS>(ne, bgeom_metric0, bgeom_metric1, bgeom_metric2, kappa, bout_streams);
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

extern "C" int laplace_tri3_hessian_block_diag_sym_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
        const real_t kappa,
        void *const RSTR values,
        const int sharing_threads,
        const uint8_t *const RSTR shared_nodes
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<3>, double>(1, nelements, nnodes, elements, geometry, kappa, 1, (double *)values + 0, sharing_threads, shared_nodes);
    }
    case (int)sizeof(float): {
        const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
        return sfem::codegen::laplace_tri3_hessian_block_diag_sym_macro_a_msoa_impl<sfem::codegen::OneElement<3>, float>(1, nelements, nnodes, elements, geometry, kappa, 1, (float *)values + 0, sharing_threads, shared_nodes);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tri3_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, typename v_t>
static int laplace_tri3_hessian_bsr_macro_a_msoa_impl(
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
  return assemble_affine_bsr<Lattice, 1, 3, s_t, v_t>(
      level, nnodes, elements, g_mets, rowptr, colidx, values, n2e_ptr, n2e_idx,
      [&](const s_t (&g)[3][1], s_t *const RSTR element_matrix) {
        laplace_d2_simplex_tri3_affine_element_matrix<s_t, Lattice::NS>(g[0][0], g[1][0], g[2][0], kappa, element_matrix);
      });
}

}  // namespace codegen
}  // namespace sfem

extern "C" int laplace_tri3_hessian_bsr_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_met0,
        const geom_t *const RSTR g_met1,
        const geom_t *const RSTR g_met2,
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
            const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
            return sfem::codegen::laplace_tri3_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<3>, double, double>(1, nelements, nnodes, elements, geometry, kappa, rowptr, colidx, (double *)values, n2e_ptr, n2e_idx);
        }
        case (int)sizeof(float): {
            const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
            return sfem::codegen::laplace_tri3_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<3>, double, float>(1, nelements, nnodes, elements, geometry, kappa, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            const geom_t *geometry[3] = {g_met0, g_met1, g_met2};
            return sfem::codegen::laplace_tri3_hessian_bsr_macro_a_msoa_impl<sfem::codegen::OneElement<3>, float, float>(1, nelements, nnodes, elements, geometry, kappa, rowptr, colidx, (float *)values, n2e_ptr, n2e_idx);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("laplace_tri3_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}
