#include <type_traits>
#include <cuda_runtime.h>
#include "laplace_d3_simplex_local.cuh"
#include "laplace_d3_simplex_hessian.cuh"
#include "geometry_kernels.cuh"
#include "kernel_diagnostics.cuh"
#include <cstdint>
#include <cstdlib>
#include "macro_walk.cuh"
#include "pair_assembly.cuh"
#include "trilinear_point.cuh"

namespace sfem {
namespace codegen {

template <typename s_t, typename g_t>
__host__ __device__ __forceinline__ const s_t *ageom_stream(
    const g_t *const RSTR source,
    s_t *const RSTR,
    std::true_type) {
  return source;
}

template <typename s_t, typename g_t>
__host__ __device__ __forceinline__ const s_t *ageom_stream(
    const g_t *const RSTR source,
    s_t *const RSTR converted,
    std::false_type) {
  converted[0] = s_t(source[0]);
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
  {27, 39, 0, 0, 0, 0, 0, 0},
  {27, 39, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_laplace_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct laplace_tet4_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int NI = ALONG ? 2 : 1;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 3 : 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = ALONG ? 5 : 7;
  static constexpr int NW = 1;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t kappa;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t h_stride;
  const s_t *h[NC];
  int nsteps;
  const s_t *steps;
  s_t *value;
  s_t *sums;

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(geometries[k][e]);
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[0 + d] = u[d][node * u_stride];
    if constexpr (ALONG) {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[(ALONG ? 1 : 0) + d] = h[d][node * h_stride];
    }
  }

  template <int S>
  __device__ __forceinline__ void energies(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const to) const {
    s_t of_other[NG][1];
    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);
    const s_t *const bgeom_metric0 = of_shape[0];
    const s_t *const bgeom_metric1 = of_shape[1];
    const s_t *const bgeom_metric2 = of_shape[2];
    const s_t *const bgeom_metric3 = of_shape[3];
    const s_t *const bgeom_metric4 = of_shape[4];
    const s_t *const bgeom_metric5 = of_shape[5];
    const s_t at_the_state[2] = {s_t(0), s_t(0)};
    const s_t *bu_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bu_streams[shape * 1 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bh_streams[shape * 1 + d] = &in[shape][(ALONG ? 1 : 0) + d];
    }
    laplace_d3_simplex_tet4_affine_objective_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bu_streams, bh_streams, ALONG ? 2 : 1, at_the_state, (ptrdiff_t)1, to);
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[1]) const {
    const s_t metric_scale = kappa;
    const s_t of_metric = metric_scale*(g[0]*s_t(integers[0]) + g[1]*s_t(integers[1]) + g[2]*s_t(integers[2]) + g[3]*s_t(integers[4]) + g[4]*s_t(integers[5]) + g[5]*s_t(integers[8]));
    w[0] = of_metric;
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_tet4_objective_steps_macro_a_msoa(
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
    void *const RSTR value,
    void *const RSTR sums,
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = macro_elements;
          kernel.geometries[0] = g_mets[0];
          kernel.geometries[1] = g_mets[1];
          kernel.geometries[2] = g_mets[2];
          kernel.geometries[3] = g_mets[3];
          kernel.geometries[4] = g_mets[4];
          kernel.geometries[5] = g_mets[5];
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const double *)ux;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const double *)hx;
          kernel.nsteps = nsteps;
          kernel.steps = (const double *)steps;
          kernel.value = (double *)value;
          kernel.sums = (double *)sums;
          sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
          return sfem::codegen::launch_status("laplace_tet4_objective_steps_macro_a_msoa");
        }
        sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.nsteps = nsteps;
        kernel.steps = (const double *)steps;
        kernel.value = (double *)value;
        kernel.sums = (double *)sums;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_objective_steps_macro_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = macro_elements;
          kernel.geometries[0] = g_mets[0];
          kernel.geometries[1] = g_mets[1];
          kernel.geometries[2] = g_mets[2];
          kernel.geometries[3] = g_mets[3];
          kernel.geometries[4] = g_mets[4];
          kernel.geometries[5] = g_mets[5];
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const float *)ux;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const float *)hx;
          kernel.nsteps = nsteps;
          kernel.steps = (const float *)steps;
          kernel.value = (float *)value;
          kernel.sums = (float *)sums;
          sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
          return sfem::codegen::launch_status("laplace_tet4_objective_steps_macro_a_msoa");
        }
        sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.nsteps = nsteps;
        kernel.steps = (const float *)steps;
        kernel.value = (float *)value;
        kernel.sums = (float *)sums;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_objective_steps_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_tet4_objective_steps_a_msoa(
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
        void *const RSTR value,
        void *const RSTR sums,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_met0;
          kernel.geometries[1] = g_met1;
          kernel.geometries[2] = g_met2;
          kernel.geometries[3] = g_met3;
          kernel.geometries[4] = g_met4;
          kernel.geometries[5] = g_met5;
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const double *)ux;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const double *)hx;
          kernel.nsteps = nsteps;
          kernel.steps = (const double *)steps;
          kernel.value = (double *)value;
          kernel.sums = (double *)sums;
          sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
          return sfem::codegen::launch_status("laplace_tet4_objective_steps_a_msoa");
        }
        sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.nsteps = nsteps;
        kernel.steps = (const double *)steps;
        kernel.value = (double *)value;
        kernel.sums = (double *)sums;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_met0;
          kernel.geometries[1] = g_met1;
          kernel.geometries[2] = g_met2;
          kernel.geometries[3] = g_met3;
          kernel.geometries[4] = g_met4;
          kernel.geometries[5] = g_met5;
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const float *)ux;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const float *)hx;
          kernel.nsteps = nsteps;
          kernel.steps = (const float *)steps;
          kernel.value = (float *)value;
          kernel.sums = (float *)sums;
          sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
          return sfem::codegen::launch_status("laplace_tet4_objective_steps_a_msoa");
        }
        sfem::codegen::laplace_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.nsteps = nsteps;
        kernel.steps = (const float *)steps;
        kernel.value = (float *)value;
        kernel.sums = (float *)sums;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_objective_steps_a_msoa");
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
  {15, 15, 0, 0, 0, 0, 0, 0},
  {15, 15, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_laplace_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tet4_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_tet4_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int NI = 1;
  static constexpr int NO = 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = 5;
  static constexpr int NW = 1;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t kappa;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(geometries[k][e]);
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[0 + d] = u[d][node * u_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    s_t of_other[NG][1];
    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);
    const s_t *const bgeom_metric0 = of_shape[0];
    const s_t *const bgeom_metric1 = of_shape[1];
    const s_t *const bgeom_metric2 = of_shape[2];
    const s_t *const bgeom_metric3 = of_shape[3];
    const s_t *const bgeom_metric4 = of_shape[4];
    const s_t *const bgeom_metric5 = of_shape[5];
    const s_t *bu_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bu_streams[shape * 1 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out[shape][d];
    }
    laplace_d3_simplex_tet4_affine_gradient_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[1]) const {
    const s_t metric_scale = kappa;
    const s_t of_metric = metric_scale*(g[0]*s_t(integers[0]) + g[1]*s_t(integers[1]) + g[2]*s_t(integers[2]) + g[3]*s_t(integers[4]) + g[4]*s_t(integers[5]) + g[5]*s_t(integers[8]));
    w[0] = of_metric;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_tet4_gradient_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_gradient_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_gradient_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_tet4_gradient_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_gradient_a_msoa");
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
  {15, 15, 0, 0, 0, 0, 0, 0},
  {15, 15, 0, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_laplace_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::laplace_tet4_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_tet4_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int NI = 1;
  static constexpr int NO = 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = 5;
  static constexpr int NW = 1;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t kappa;
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(geometries[k][e]);
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[0 + d] = h[d][node * h_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    s_t of_other[NG][1];
    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);
    const s_t *const bgeom_metric0 = of_shape[0];
    const s_t *const bgeom_metric1 = of_shape[1];
    const s_t *const bgeom_metric2 = of_shape[2];
    const s_t *const bgeom_metric3 = of_shape[3];
    const s_t *const bgeom_metric4 = of_shape[4];
    const s_t *const bgeom_metric5 = of_shape[5];
    const s_t *bh_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bh_streams[shape * 1 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out[shape][d];
    }
    laplace_d3_simplex_tet4_affine_apply_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[1]) const {
    const s_t metric_scale = kappa;
    const s_t of_metric = metric_scale*(g[0]*s_t(integers[0]) + g[1]*s_t(integers[1]) + g[2]*s_t(integers[2]) + g[3]*s_t(integers[4]) + g[4]*s_t(integers[5]) + g[5]*s_t(integers[8]));
    w[0] = of_metric;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_tet4_apply_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_tet4_apply_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_apply_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_tet4_apply_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_apply_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_tet4_apply_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_tet4_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_tet4_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_tet4_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 4;
  static constexpr int NI = 0;
  static constexpr int NO = 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = 7;
  static constexpr int NW = 1;
  static constexpr bool UNIFORM = true;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t kappa;
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(geometries[k][e]);
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    s_t of_other[NG][1];
    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);
    const s_t *const bgeom_metric0 = of_shape[0];
    const s_t *const bgeom_metric1 = of_shape[1];
    const s_t *const bgeom_metric2 = of_shape[2];
    const s_t *const bgeom_metric3 = of_shape[3];
    const s_t *const bgeom_metric4 = of_shape[4];
    const s_t *const bgeom_metric5 = of_shape[5];
    s_t *bout_streams[4];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out[shape][d];
    }
    laplace_d3_simplex_tet4_affine_hessian_block_diag_sym_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bout_streams);
  }

  static __host__ __device__ constexpr int entry(const int c) {
    constexpr int at[NO] = {0};
    return at[c];
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[1]) const {
    const s_t metric_scale = kappa;
    const s_t of_metric = metric_scale*(g[0]*s_t(integers[0]) + g[1]*s_t(integers[1]) + g[2]*s_t(integers[2]) + g[3]*s_t(integers[4]) + g[4]*s_t(integers[5]) + g[5]*s_t(integers[8]));
    w[0] = of_metric;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_tet4_hessian_block_diag_sym_macro_a_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR g_mets,
    const real_t kappa,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)out0;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_hessian_block_diag_sym_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_mets[0];
        kernel.geometries[1] = g_mets[1];
        kernel.geometries[2] = g_mets[2];
        kernel.geometries[3] = g_mets[3];
        kernel.geometries[4] = g_mets[4];
        kernel.geometries[5] = g_mets[5];
        kernel.kappa = kappa;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)out0;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_hessian_block_diag_sym_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_tet4_hessian_block_diag_sym_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.out_stride = 1;
        kernel.out_components[0] = (double *)values + 0;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        kernel.kappa = kappa;
        kernel.out_stride = 1;
        kernel.out_components[0] = (float *)values + 0;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_tet4_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename s_t>
struct laplace_tet4_hessian_bsr_a_msoa_pairs {
  using scalar = s_t;
  static constexpr int NC = 1;
  static constexpr int NS = 4;
  static constexpr int NG = 6;

  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t kappa;

  // The place of node k in the connectivity.
  static __device__ __forceinline__ int place(const int k) {
    static constexpr __constant__ int at[NS] = {0, 1, 2, 3};
    return at[k];
  }

  // The integrals of d_i(phi_a) d_j(phi_b) over the reference element, by i and then j.
  static __device__ __forceinline__ const s_t *integrals(const int a, const int b) {
    static constexpr __constant__ s_t of_pair[NS * NS][9] = {
        {s_t(1) / 6, s_t(1) / 6, s_t(1) / 6, s_t(1) / 6, s_t(1) / 6, s_t(1) / 6, s_t(1) / 6, s_t(1) / 6, s_t(1) / 6},
        {s_t(-1) / 6, s_t(0), s_t(0), s_t(-1) / 6, s_t(0), s_t(0), s_t(-1) / 6, s_t(0), s_t(0)},
        {s_t(0), s_t(-1) / 6, s_t(0), s_t(0), s_t(-1) / 6, s_t(0), s_t(0), s_t(-1) / 6, s_t(0)},
        {s_t(0), s_t(0), s_t(-1) / 6, s_t(0), s_t(0), s_t(-1) / 6, s_t(0), s_t(0), s_t(-1) / 6},
        {s_t(-1) / 6, s_t(-1) / 6, s_t(-1) / 6, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(1) / 6, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(1) / 6, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(1) / 6, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(-1) / 6, s_t(-1) / 6, s_t(-1) / 6, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(1) / 6, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 6, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 6, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 6, s_t(-1) / 6, s_t(-1) / 6},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 6, s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 6, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 6},
    };
    return of_pair[a * NS + b];
  }

  __device__ __forceinline__ void entry(const s_t (&g)[NG], const s_t *const of_pair, s_t (&w)[NC * NC]) const {
    const s_t metric_scale = s_t(6)*kappa;
    const s_t of_metric = metric_scale*(g[0]*of_pair[0] + g[1]*of_pair[1] + g[1]*of_pair[3] + g[2]*of_pair[2] + g[2]*of_pair[6] + g[3]*of_pair[4] + g[4]*of_pair[5] + g[4]*of_pair[7] + g[5]*of_pair[8]);
    w[0] = of_metric;
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_tet4_hessian_bsr_macro_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            sfem::codegen::laplace_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = macro_elements;
            kernel.geometries[0] = g_mets[0];
            kernel.geometries[1] = g_mets[1];
            kernel.geometries[2] = g_mets[2];
            kernel.geometries[3] = g_mets[3];
            kernel.geometries[4] = g_mets[4];
            kernel.geometries[5] = g_mets[5];
            kernel.kappa = kappa;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroTetrahedron>(kernel, nelements, level, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_tet4_hessian_bsr_macro_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::laplace_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = macro_elements;
            kernel.geometries[0] = g_mets[0];
            kernel.geometries[1] = g_mets[1];
            kernel.geometries[2] = g_mets[2];
            kernel.geometries[3] = g_mets[3];
            kernel.geometries[4] = g_mets[4];
            kernel.geometries[5] = g_mets[5];
            kernel.kappa = kappa;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroTetrahedron>(kernel, nelements, level, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_tet4_hessian_bsr_macro_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::laplace_tet4_hessian_bsr_a_msoa_pairs<float> kernel{};
            kernel.elements = macro_elements;
            kernel.geometries[0] = g_mets[0];
            kernel.geometries[1] = g_mets[1];
            kernel.geometries[2] = g_mets[2];
            kernel.geometries[3] = g_mets[3];
            kernel.geometries[4] = g_mets[4];
            kernel.geometries[5] = g_mets[5];
            kernel.kappa = kappa;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroTetrahedron>(kernel, nelements, level, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_tet4_hessian_bsr_macro_a_msoa");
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

extern "C" int cu_laplace_tet4_hessian_bsr_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            sfem::codegen::laplace_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_met0;
            kernel.geometries[1] = g_met1;
            kernel.geometries[2] = g_met2;
            kernel.geometries[3] = g_met3;
            kernel.geometries[4] = g_met4;
            kernel.geometries[5] = g_met5;
            kernel.kappa = kappa;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_tet4_hessian_bsr_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::laplace_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_met0;
            kernel.geometries[1] = g_met1;
            kernel.geometries[2] = g_met2;
            kernel.geometries[3] = g_met3;
            kernel.geometries[4] = g_met4;
            kernel.geometries[5] = g_met5;
            kernel.kappa = kappa;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_tet4_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::laplace_tet4_hessian_bsr_a_msoa_pairs<float> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_met0;
            kernel.geometries[1] = g_met1;
            kernel.geometries[2] = g_met2;
            kernel.geometries[3] = g_met3;
            kernel.geometries[4] = g_met4;
            kernel.geometries[5] = g_met5;
            kernel.kappa = kappa;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_tet4_hessian_bsr_a_msoa");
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
