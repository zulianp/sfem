#include <type_traits>
#include <cuda_runtime.h>
#include "linear_elasticity_d2_simplex_local.cuh"
#include "linear_elasticity_d2_simplex_hessian.cuh"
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

static const KernelDiagnostics linear_elasticity_tri3_objective_soa_diagnostics_data = {
  "linear_elasticity_tri3_objective_soa",
  "TRI3",
  2,
  1,
  3,
  16,
  1,
  5,
  6,
  1,
  2,
  6,
  0,
  0,
  0,
  1,
  1,
  {44, 68, 1, 0, 0, 0, 0, 0},
  {44, 68, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tri3_objective_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tri3_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct linear_elasticity_tri3_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int NS = 3;
  static constexpr int NI = ALONG ? 4 : 2;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 3 : 1;
  static constexpr int NG = 5;
  static constexpr int SINGLE_LEVEL = ALONG ? 0 : 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t h_stride;
  const s_t *h[NC];
  int nsteps;
  const s_t *steps;
  s_t *value;
  s_t *sums;

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
#pragma unroll
    for (int k = 0; k < NG; ++k) g[k] = s_t(geometries[k][e]);
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[0 + d] = u[d][node * u_stride];
    if constexpr (ALONG) {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[(ALONG ? 2 : 0) + d] = h[d][node * h_stride];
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
    const s_t *const bdet0 = of_shape[4];
    const s_t at_the_state[2] = {s_t(0), s_t(0)};
    const s_t *bu_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bh_streams[shape * 2 + d] = &in[shape][(ALONG ? 2 : 0) + d];
    }
    linear_elasticity_d2_simplex_tri3_affine_objective_block<s_t, NS>(badj0, badj1, badj2, badj3, bdet0, lmbda, mu, bu_streams, bh_streams, ALONG ? 2 : 1, at_the_state, (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tri3_objective_steps_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_det0,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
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
          sfem::codegen::linear_elasticity_tri3_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_adj0;
          kernel.geometries[1] = g_adj1;
          kernel.geometries[2] = g_adj2;
          kernel.geometries[3] = g_adj3;
          kernel.geometries[4] = g_det0;
          kernel.lmbda = lmbda;
          kernel.mu = mu;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const double *)ux;
          kernel.u[1] = (const double *)uy;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const double *)hx;
          kernel.h[1] = (const double *)hy;
          kernel.nsteps = nsteps;
          kernel.steps = (const double *)steps;
          kernel.value = (double *)value;
          kernel.sums = (double *)sums;
          sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
          return sfem::codegen::launch_status("linear_elasticity_tri3_objective_steps_a_msoa");
        }
        sfem::codegen::linear_elasticity_tri3_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.nsteps = nsteps;
        kernel.steps = (const double *)steps;
        kernel.value = (double *)value;
        kernel.sums = (double *)sums;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tri3_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_adj0;
          kernel.geometries[1] = g_adj1;
          kernel.geometries[2] = g_adj2;
          kernel.geometries[3] = g_adj3;
          kernel.geometries[4] = g_det0;
          kernel.lmbda = lmbda;
          kernel.mu = mu;
          kernel.u_stride = u_stride;
          kernel.u[0] = (const float *)ux;
          kernel.u[1] = (const float *)uy;
          kernel.h_stride = h_stride;
          kernel.h[0] = (const float *)hx;
          kernel.h[1] = (const float *)hy;
          kernel.nsteps = nsteps;
          kernel.steps = (const float *)steps;
          kernel.value = (float *)value;
          kernel.sums = (float *)sums;
          sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
          return sfem::codegen::launch_status("linear_elasticity_tri3_objective_steps_a_msoa");
        }
        sfem::codegen::linear_elasticity_tri3_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.nsteps = nsteps;
        kernel.steps = (const float *)steps;
        kernel.value = (float *)value;
        kernel.sums = (float *)sums;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_objective_steps_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tri3_objective_steps_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics linear_elasticity_tri3_gradient_soa_diagnostics_data = {
  "linear_elasticity_tri3_gradient_soa",
  "TRI3",
  2,
  1,
  3,
  16,
  1,
  5,
  6,
  1,
  2,
  6,
  0,
  0,
  0,
  6,
  6,
  {24, 25, 1, 0, 0, 0, 0, 0},
  {24, 25, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tri3_gradient_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tri3_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tri3_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int NS = 3;
  static constexpr int NI = 2;
  static constexpr int NO = 2;
  static constexpr int NG = 5;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2};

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
    const s_t *const bdet0 = of_shape[4];
    const s_t *bu_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bout_streams[shape * 2 + d] = &out[shape][d];
    }
    linear_elasticity_d2_simplex_tri3_affine_gradient_block<s_t, NS>(badj0, badj1, badj2, badj3, bdet0, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tri3_gradient_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_det0,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tri3_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tri3_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_gradient_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tri3_gradient_a_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics linear_elasticity_tri3_apply_soa_diagnostics_data = {
  "linear_elasticity_tri3_apply_soa",
  "TRI3",
  2,
  1,
  3,
  16,
  1,
  5,
  6,
  1,
  2,
  0,
  6,
  0,
  0,
  6,
  6,
  {24, 25, 1, 0, 0, 0, 0, 0},
  {24, 25, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tri3_apply_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tri3_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tri3_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int NS = 3;
  static constexpr int NI = 2;
  static constexpr int NO = 2;
  static constexpr int NG = 5;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2};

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
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const bdet0 = of_shape[4];
    const s_t *bh_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bh_streams[shape * 2 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bout_streams[shape * 2 + d] = &out[shape][d];
    }
    linear_elasticity_d2_simplex_tri3_affine_apply_block<s_t, NS>(badj0, badj1, badj2, badj3, bdet0, lmbda, mu, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tri3_apply_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_det0,
        const real_t lmbda,
        const real_t mu,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tri3_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tri3_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tri3_apply_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tri3_hessian_diag_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 3;
  static constexpr int NI = 0;
  static constexpr int NO = 2;
  static constexpr int NG = 5;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2};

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
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const bdet0 = of_shape[4];
    s_t *bout_streams[6];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bout_streams[shape * 2 + d] = &out[shape][d];
    }
    linear_elasticity_d2_simplex_tri3_affine_hessian_diag_block<s_t, NS>(badj0, badj1, badj2, badj3, bdet0, lmbda, mu, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tri3_hessian_diag_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_det0,
        const real_t lmbda,
        const real_t mu,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tri3_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 2;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_diag_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tri3_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 2;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_diag_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tri3_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tri3_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 3;
  static constexpr int NI = 0;
  static constexpr int NO = 3;
  static constexpr int NG = 5;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2};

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
    const s_t *const badj0 = of_shape[0];
    const s_t *const badj1 = of_shape[1];
    const s_t *const badj2 = of_shape[2];
    const s_t *const badj3 = of_shape[3];
    const s_t *const bdet0 = of_shape[4];
    s_t *bout_streams[9];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    linear_elasticity_d2_simplex_tri3_affine_hessian_block_diag_sym_block<s_t, NS>(badj0, badj1, badj2, badj3, bdet0, lmbda, mu, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tri3_hessian_block_diag_sym_a_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_det0,
        const real_t lmbda,
        const real_t mu,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tri3_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tri3_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<3>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_adj0;
        kernel.geometries[1] = g_adj1;
        kernel.geometries[2] = g_adj2;
        kernel.geometries[3] = g_adj3;
        kernel.geometries[4] = g_det0;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tri3_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename s_t>
struct linear_elasticity_tri3_hessian_bsr_a_msoa_pairs {
  using scalar = s_t;
  static constexpr int NC = 2;
  static constexpr int NS = 3;
  static constexpr int NG = 5;

  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;

  // The place of node k in the connectivity.
  static __device__ __forceinline__ int place(const int k) {
    static constexpr __constant__ int at[NS] = {0, 1, 2};
    return at[k];
  }

  // The integrals of d_i(phi_a) d_j(phi_b) over the reference element, by i and then j.
  static __device__ __forceinline__ const s_t *integrals(const int a, const int b) {
    static constexpr __constant__ s_t of_pair[NS * NS][4] = {
        {s_t(1) / 2, s_t(1) / 2, s_t(1) / 2, s_t(1) / 2},
        {s_t(-1) / 2, s_t(0), s_t(-1) / 2, s_t(0)},
        {s_t(0), s_t(-1) / 2, s_t(0), s_t(-1) / 2},
        {s_t(-1) / 2, s_t(-1) / 2, s_t(0), s_t(0)},
        {s_t(1) / 2, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(1) / 2, s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(-1) / 2, s_t(-1) / 2},
        {s_t(0), s_t(0), s_t(1) / 2, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(1) / 2},
    };
    return of_pair[a * NS + b];
  }

  __device__ __forceinline__ void entry(const s_t (&g)[NG], const s_t *const of_pair, s_t (&w)[NC * NC]) const {
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t weight = pow_m1(g[4]);
    const s_t half00 = adj_value0*of_pair[0] + adj_value2*of_pair[2];
    const s_t half01 = adj_value1*of_pair[0] + adj_value3*of_pair[2];
    const s_t half10 = adj_value0*of_pair[1] + adj_value2*of_pair[3];
    const s_t half11 = adj_value1*of_pair[1] + adj_value3*of_pair[3];
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value2*half10);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value3*half10);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value2*half11);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value3*half11);
    const s_t w_t0 = lmbda + s_t(2)*mu;
    w[0] = mu*pulled11 + pulled00*w_t0;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled10 + mu*pulled01;
    w[3] = mu*pulled00 + pulled11*w_t0;
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tri3_hessian_bsr_a_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const RSTR g_adj0,
        const geom_t *const RSTR g_adj1,
        const geom_t *const RSTR g_adj2,
        const geom_t *const RSTR g_adj3,
        const geom_t *const RSTR g_det0,
        const real_t lmbda,
        const real_t mu,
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
            sfem::codegen::linear_elasticity_tri3_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_adj0;
            kernel.geometries[1] = g_adj1;
            kernel.geometries[2] = g_adj2;
            kernel.geometries[3] = g_adj3;
            kernel.geometries[4] = g_det0;
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_bsr_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tri3_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_adj0;
            kernel.geometries[1] = g_adj1;
            kernel.geometries[2] = g_adj2;
            kernel.geometries[3] = g_adj3;
            kernel.geometries[4] = g_det0;
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tri3_hessian_bsr_a_msoa_pairs<float> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_adj0;
            kernel.geometries[1] = g_adj1;
            kernel.geometries[2] = g_adj2;
            kernel.geometries[3] = g_adj3;
            kernel.geometries[4] = g_det0;
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tri3_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("linear_elasticity_tri3_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}
