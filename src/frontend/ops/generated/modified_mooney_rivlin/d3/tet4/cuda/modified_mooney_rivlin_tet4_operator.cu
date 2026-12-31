#include <type_traits>
#include <cuda_runtime.h>
#include "modified_mooney_rivlin_d3_simplex_local.cuh"
#include "modified_mooney_rivlin_d3_simplex_hessian.cuh"
#include "quad_tet_q1.cuh"
#include "tet4_q1.cuh"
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
  {110, 143, 2, 0, 1, 0, 1, 0},
  {110, 143, 2, 0, 1, 0, 1, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_modified_mooney_rivlin_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = ALONG ? 6 : 3;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 0 : 1;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = ALONG ? 3 : 4;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t c1;
  s_t c2;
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
    for (int d = 0; d < NC; ++d) in[(ALONG ? 3 : 0) + d] = h[d][node * h_stride];
    }
  }

  template <int S>
  __device__ __forceinline__ void energies(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const to) const {
    s_t of_other[NG][1];
    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const badj4 = of_shape[4];
    const s_t *const badj5 = of_shape[5];
    const s_t *const badj6 = of_shape[6];
    const s_t *const badj7 = of_shape[7];
    const s_t *const badj8 = of_shape[8];
    const s_t *const bdet0 = of_shape[9];
    const s_t at_the_state[2] = {s_t(0), s_t(0)};
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][(ALONG ? 3 : 0) + d];
    }
    modified_mooney_rivlin_d3_simplex_tet4_objective_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa(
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
    void *const RSTR value,
    void *const RSTR sums,
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = macro_elements;
          kernel.geometries[0] = g_jacs[0];
          kernel.geometries[1] = g_jacs[1];
          kernel.geometries[2] = g_jacs[2];
          kernel.geometries[3] = g_jacs[3];
          kernel.geometries[4] = g_jacs[4];
          kernel.geometries[5] = g_jacs[5];
          kernel.geometries[6] = g_jacs[6];
          kernel.geometries[7] = g_jacs[7];
          kernel.geometries[8] = g_jacs[8];
          kernel.geometries[9] = g_jacs[9];
          kernel.c1 = c1;
          kernel.c2 = c2;
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const double *)ux;
          kernel.u[1] = (const double *)uy;
          kernel.u[2] = (const double *)uz;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const double *)hx;
          kernel.h[1] = (const double *)hy;
          kernel.h[2] = (const double *)hz;
          kernel.nsteps = nsteps;
          kernel.steps = (const double *)steps;
          kernel.value = (double *)value;
          kernel.sums = (double *)sums;
          sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
          return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa");
        }
        sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.h[2] = (const double *)hz;
        kernel.nsteps = nsteps;
        kernel.steps = (const double *)steps;
        kernel.value = (double *)value;
        kernel.sums = (double *)sums;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = macro_elements;
          kernel.geometries[0] = g_jacs[0];
          kernel.geometries[1] = g_jacs[1];
          kernel.geometries[2] = g_jacs[2];
          kernel.geometries[3] = g_jacs[3];
          kernel.geometries[4] = g_jacs[4];
          kernel.geometries[5] = g_jacs[5];
          kernel.geometries[6] = g_jacs[6];
          kernel.geometries[7] = g_jacs[7];
          kernel.geometries[8] = g_jacs[8];
          kernel.geometries[9] = g_jacs[9];
          kernel.c1 = c1;
          kernel.c2 = c2;
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const float *)ux;
          kernel.u[1] = (const float *)uy;
          kernel.u[2] = (const float *)uz;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const float *)hx;
          kernel.h[1] = (const float *)hy;
          kernel.h[2] = (const float *)hz;
          kernel.nsteps = nsteps;
          kernel.steps = (const float *)steps;
          kernel.value = (float *)value;
          kernel.sums = (float *)sums;
          sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
          return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa");
        }
        sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.h[2] = (const float *)hz;
        kernel.nsteps = nsteps;
        kernel.steps = (const float *)steps;
        kernel.value = (float *)value;
        kernel.sums = (float *)sums;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tet4_objective_steps_a_msoa(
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
        void *const RSTR value,
        void *const RSTR sums,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_adj0;
          kernel.geometries[1] = g_adj1;
          kernel.geometries[2] = g_adj2;
          kernel.geometries[3] = g_adj3;
          kernel.geometries[4] = g_adj4;
          kernel.geometries[5] = g_adj5;
          kernel.geometries[6] = g_adj6;
          kernel.geometries[7] = g_adj7;
          kernel.geometries[8] = g_adj8;
          kernel.geometries[9] = g_det0;
          kernel.c1 = c1;
          kernel.c2 = c2;
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const double *)ux;
          kernel.u[1] = (const double *)uy;
          kernel.u[2] = (const double *)uz;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const double *)hx;
          kernel.h[1] = (const double *)hy;
          kernel.h[2] = (const double *)hz;
          kernel.nsteps = nsteps;
          kernel.steps = (const double *)steps;
          kernel.value = (double *)value;
          kernel.sums = (double *)sums;
          sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
          return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_a_msoa");
        }
        sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.h[2] = (const double *)hz;
        kernel.nsteps = nsteps;
        kernel.steps = (const double *)steps;
        kernel.value = (double *)value;
        kernel.sums = (double *)sums;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_adj0;
          kernel.geometries[1] = g_adj1;
          kernel.geometries[2] = g_adj2;
          kernel.geometries[3] = g_adj3;
          kernel.geometries[4] = g_adj4;
          kernel.geometries[5] = g_adj5;
          kernel.geometries[6] = g_adj6;
          kernel.geometries[7] = g_adj7;
          kernel.geometries[8] = g_adj8;
          kernel.geometries[9] = g_det0;
          kernel.c1 = c1;
          kernel.c2 = c2;
          kernel.kappa = kappa;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const float *)ux;
          kernel.u[1] = (const float *)uy;
          kernel.u[2] = (const float *)uz;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const float *)hx;
          kernel.h[1] = (const float *)hy;
          kernel.h[2] = (const float *)hz;
          kernel.nsteps = nsteps;
          kernel.steps = (const float *)steps;
          kernel.value = (float *)value;
          kernel.sums = (float *)sums;
          sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
          return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_a_msoa");
        }
        sfem::codegen::modified_mooney_rivlin_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.h[2] = (const float *)hz;
        kernel.nsteps = nsteps;
        kernel.steps = (const float *)steps;
        kernel.value = (float *)value;
        kernel.sums = (float *)sums;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_objective_steps_a_msoa");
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
  {157, 195, 2, 0, 1, 0, 1, 0},
  {157, 195, 2, 0, 1, 0, 1, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_modified_mooney_rivlin_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tet4_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tet4_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t c1;
  s_t c2;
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
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const badj4 = of_shape[4];
    const s_t *const badj5 = of_shape[5];
    const s_t *const badj6 = of_shape[6];
    const s_t *const badj7 = of_shape[7];
    const s_t *const badj8 = of_shape[8];
    const s_t *const bdet0 = of_shape[9];
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    modified_mooney_rivlin_d3_simplex_tet4_gradient_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tet4_gradient_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_gradient_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_gradient_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tet4_gradient_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_gradient_a_msoa");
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
  {915, 1292, 4, 0, 1, 0, 1, 0},
  {915, 1292, 4, 0, 1, 0, 1, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_modified_mooney_rivlin_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tet4_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tet4_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = 6;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 2;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t c1;
  s_t c2;
  s_t kappa;
  ptrdiff_t u_stride;
  const s_t *u[NC];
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
    for (int d = 0; d < NC; ++d) in[0 + d] = u[d][node * u_stride];
#pragma unroll
    for (int d = 0; d < NC; ++d) in[3 + d] = h[d][node * h_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    s_t of_other[NG][1];
    const auto &of_shape = Lattice::geometry(shape_of, reinterpret_cast<const s_t(&)[NG][1]>(g), of_other);
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const badj4 = of_shape[4];
    const s_t *const badj5 = of_shape[5];
    const s_t *const badj6 = of_shape[6];
    const s_t *const badj7 = of_shape[7];
    const s_t *const badj8 = of_shape[8];
    const s_t *const bdet0 = of_shape[9];
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    s_t *bout_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    modified_mooney_rivlin_d3_simplex_tet4_apply_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tet4_apply_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.h[2] = (const double *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_apply_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.h[2] = (const float *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_apply_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tet4_apply_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.h[2] = (const double *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.h[2] = (const float *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t c1;
  s_t c2;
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
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const badj4 = of_shape[4];
    const s_t *const badj5 = of_shape[5];
    const s_t *const badj6 = of_shape[6];
    const s_t *const badj7 = of_shape[7];
    const s_t *const badj8 = of_shape[8];
    const s_t *const bdet0 = of_shape[9];
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    modified_mooney_rivlin_d3_simplex_tet4_hessian_diag_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)out0;
        kernel.out_components[1] = (double *)out1;
        kernel.out_components[2] = (double *)out2;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)out0;
        kernel.out_components[1] = (float *)out1;
        kernel.out_components[2] = (float *)out2;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_diag_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_diag_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_diag_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = 3;
  static constexpr int NO = 6;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 2;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t c1;
  s_t c2;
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
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const badj4 = of_shape[4];
    const s_t *const badj5 = of_shape[5];
    const s_t *const badj6 = of_shape[6];
    const s_t *const badj7 = of_shape[7];
    const s_t *const badj8 = of_shape[8];
    const s_t *const bdet0 = of_shape[9];
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[24];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 6; ++d) bout_streams[shape * 6 + d] = &out[shape][d];
    }
    modified_mooney_rivlin_d3_simplex_tet4_hessian_block_diag_sym_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, c1, c2, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)out0;
        kernel.out_components[1] = (double *)out1;
        kernel.out_components[2] = (double *)out2;
        kernel.out_components[3] = (double *)out3;
        kernel.out_components[4] = (double *)out4;
        kernel.out_components[5] = (double *)out5;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.geometries[0] = g_jacs[0];
        kernel.geometries[1] = g_jacs[1];
        kernel.geometries[2] = g_jacs[2];
        kernel.geometries[3] = g_jacs[3];
        kernel.geometries[4] = g_jacs[4];
        kernel.geometries[5] = g_jacs[5];
        kernel.geometries[6] = g_jacs[6];
        kernel.geometries[7] = g_jacs[7];
        kernel.geometries[8] = g_jacs[8];
        kernel.geometries[9] = g_jacs[9];
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)out0;
        kernel.out_components[1] = (float *)out1;
        kernel.out_components[2] = (float *)out2;
        kernel.out_components[3] = (float *)out3;
        kernel.out_components[4] = (float *)out4;
        kernel.out_components[5] = (float *)out5;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_block_diag_sym_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = 6;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        kernel.out_components[3] = (double *)values + 3;
        kernel.out_components[4] = (double *)values + 4;
        kernel.out_components[5] = (double *)values + 5;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_adj4;
        kernel.geometries[5] = g_adj5;
        kernel.geometries[6] = g_adj6;
        kernel.geometries[7] = g_adj7;
        kernel.geometries[8] = g_adj8;
        kernel.geometries[9] = g_det0;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = 6;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        kernel.out_components[3] = (float *)values + 3;
        kernel.out_components[4] = (float *)values + 4;
        kernel.out_components[5] = (float *)values + 5;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

__host__ __device__ __forceinline__ void modified_mooney_rivlin_tet4_hessian_a_msoa_find_cols(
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

template <typename s_t, typename v_t>
__host__ __device__ __forceinline__ void modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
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
    has_row[i] = lenrow > 0;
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
            atomicAdd(&(block[bi * NC + bj]), v_t(element_matrix[row * (NC * NS) + col]));
          }
        }
      }
    }
  }
}

template <typename s_t>
__host__ __device__ __forceinline__ void modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_block_diag_sym(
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
        atomicAdd(&(block[sym++]), element_matrix[row * NDOFS + col]);
      }
    }
  }
}

template <typename s_t, typename v_t, typename g_t, int FORMAT, bool PROJECT = false>
__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl(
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
  for (ptrdiff_t element = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; element < nelements; element += (ptrdiff_t)blockDim.x * gridDim.x) {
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

    for (int shape = 0; shape < NS; ++shape) ev[shape] = elements[shape][element];
    if constexpr (FORMAT == 1) {
      bool touches = false;
      for (int shape = 0; shape < NS; ++shape) touches |= rowptr[ev[shape]] < rowptr[ev[shape] + 1];
      if (!touches) continue;
    }

    for (int shape = 0; shape < NS; ++shape) {
      const idx_t node = ev[shape];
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
      modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_bsr(ev, element_matrix, rowptr, colidx, values);
    } else if constexpr (FORMAT == 6) {
      modified_mooney_rivlin_tet4_hessian_a_msoa_scatter_block_diag_sym(ev, element_matrix, values);
    }
  }

}

} // namespace codegen
} // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_bsr_a_msoa(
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
        void *const stream
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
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

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_bsr_psd_a_msoa(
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
        void *const stream
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, float, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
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

extern "C" int cu_modified_mooney_rivlin_tet4_hessian_block_diag_sym_psd_a_msoa(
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
        void *const stream
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = 256;
        const int grid_size = (int)((nelements + block_size - 1) / block_size);
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<double, double, geom_t, 6, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, nullptr, nullptr, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
    }
    case (int)sizeof(float): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = 256;
        const int grid_size = (int)((nelements + block_size - 1) / block_size);
        sfem::codegen::modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl<float, float, geom_t, 6, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, nullptr, nullptr, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tet4_hessian_a_msoa_assemble_impl");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tet4_hessian_block_diag_sym_psd_a_msoa", -1, (int)scalar_bytes);
}
