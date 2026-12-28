#include <type_traits>
#include <cuda_runtime.h>
#include "linear_elasticity_d3_simplex_local.cuh"
#include "linear_elasticity_d3_simplex_hessian.cuh"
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
  {133, 181, 1, 0, 0, 0, 0, 0},
  {133, 181, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tet4_objective_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = ALONG ? 6 : 3;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 3 : 1;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = ALONG ? 3 : 4;
  static constexpr int NW = 9;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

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
    linear_elasticity_d3_simplex_tet4_affine_objective_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bu_streams, bh_streams, ALONG ? 2 : 1, at_the_state, (ptrdiff_t)1, to);
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[9]) const {
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t adj_value4 = g[4];
    const s_t adj_value5 = g[5];
    const s_t adj_value6 = g[6];
    const s_t adj_value7 = g[7];
    const s_t adj_value8 = g[8];
    const s_t weight = ((s_t(1) / s_t(6)))/g[9];
    const s_t half00 = adj_value0*s_t(integers[0]) + adj_value3*s_t(integers[3]) + adj_value6*s_t(integers[6]);
    const s_t half01 = adj_value1*s_t(integers[0]) + adj_value4*s_t(integers[3]) + adj_value7*s_t(integers[6]);
    const s_t half02 = adj_value2*s_t(integers[0]) + adj_value5*s_t(integers[3]) + adj_value8*s_t(integers[6]);
    const s_t half10 = adj_value0*s_t(integers[1]) + adj_value3*s_t(integers[4]) + adj_value6*s_t(integers[7]);
    const s_t half11 = adj_value1*s_t(integers[1]) + adj_value4*s_t(integers[4]) + adj_value7*s_t(integers[7]);
    const s_t half12 = adj_value2*s_t(integers[1]) + adj_value5*s_t(integers[4]) + adj_value8*s_t(integers[7]);
    const s_t half20 = adj_value0*s_t(integers[2]) + adj_value3*s_t(integers[5]) + adj_value6*s_t(integers[8]);
    const s_t half21 = adj_value1*s_t(integers[2]) + adj_value4*s_t(integers[5]) + adj_value7*s_t(integers[8]);
    const s_t half22 = adj_value2*s_t(integers[2]) + adj_value5*s_t(integers[5]) + adj_value8*s_t(integers[8]);
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value3*half10 + adj_value6*half20);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value4*half10 + adj_value7*half20);
    const s_t pulled02 = weight*(adj_value2*half00 + adj_value5*half10 + adj_value8*half20);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value3*half11 + adj_value6*half21);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value4*half11 + adj_value7*half21);
    const s_t pulled12 = weight*(adj_value2*half01 + adj_value5*half11 + adj_value8*half21);
    const s_t pulled20 = weight*(adj_value0*half02 + adj_value3*half12 + adj_value6*half22);
    const s_t pulled21 = weight*(adj_value1*half02 + adj_value4*half12 + adj_value7*half22);
    const s_t pulled22 = weight*(adj_value2*half02 + adj_value5*half12 + adj_value8*half22);
    const s_t w_t0 = mu*pulled11;
    const s_t w_t1 = mu*pulled22;
    const s_t w_t2 = lmbda + s_t(2)*mu;
    const s_t w_t3 = mu*pulled00;
    w[0] = pulled00*w_t2 + w_t0 + w_t1;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled02 + mu*pulled20;
    w[3] = lmbda*pulled10 + mu*pulled01;
    w[4] = pulled11*w_t2 + w_t1 + w_t3;
    w[5] = lmbda*pulled12 + mu*pulled21;
    w[6] = lmbda*pulled20 + mu*pulled02;
    w[7] = lmbda*pulled21 + mu*pulled12;
    w[8] = pulled22*w_t2 + w_t0 + w_t3;
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet4_objective_steps_macro_a_msoa(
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
    void *const RSTR value,
    void *const RSTR sums,
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double, false> kernel{};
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
          kernel.lmbda = lmbda;
          kernel.mu = mu;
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
          return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_macro_a_msoa");
        }
        sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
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
        return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_macro_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float, false> kernel{};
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
          kernel.lmbda = lmbda;
          kernel.mu = mu;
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
          return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_macro_a_msoa");
        }
        sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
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
        return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_linear_elasticity_tet4_objective_steps_a_msoa(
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
        void *const RSTR value,
        void *const RSTR sums,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double, false> kernel{};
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
          kernel.lmbda = lmbda;
          kernel.mu = mu;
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
          return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_a_msoa");
        }
        sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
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
        return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float, false> kernel{};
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
          kernel.lmbda = lmbda;
          kernel.mu = mu;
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
          return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_a_msoa");
        }
        sfem::codegen::linear_elasticity_tet4_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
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
        return sfem::codegen::launch_status("linear_elasticity_tet4_objective_steps_a_msoa");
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
  {71, 69, 1, 0, 0, 0, 0, 0},
  {71, 69, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tet4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet4_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet4_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 9;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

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
    linear_elasticity_d3_simplex_tet4_affine_gradient_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[9]) const {
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t adj_value4 = g[4];
    const s_t adj_value5 = g[5];
    const s_t adj_value6 = g[6];
    const s_t adj_value7 = g[7];
    const s_t adj_value8 = g[8];
    const s_t weight = ((s_t(1) / s_t(6)))/g[9];
    const s_t half00 = adj_value0*s_t(integers[0]) + adj_value3*s_t(integers[3]) + adj_value6*s_t(integers[6]);
    const s_t half01 = adj_value1*s_t(integers[0]) + adj_value4*s_t(integers[3]) + adj_value7*s_t(integers[6]);
    const s_t half02 = adj_value2*s_t(integers[0]) + adj_value5*s_t(integers[3]) + adj_value8*s_t(integers[6]);
    const s_t half10 = adj_value0*s_t(integers[1]) + adj_value3*s_t(integers[4]) + adj_value6*s_t(integers[7]);
    const s_t half11 = adj_value1*s_t(integers[1]) + adj_value4*s_t(integers[4]) + adj_value7*s_t(integers[7]);
    const s_t half12 = adj_value2*s_t(integers[1]) + adj_value5*s_t(integers[4]) + adj_value8*s_t(integers[7]);
    const s_t half20 = adj_value0*s_t(integers[2]) + adj_value3*s_t(integers[5]) + adj_value6*s_t(integers[8]);
    const s_t half21 = adj_value1*s_t(integers[2]) + adj_value4*s_t(integers[5]) + adj_value7*s_t(integers[8]);
    const s_t half22 = adj_value2*s_t(integers[2]) + adj_value5*s_t(integers[5]) + adj_value8*s_t(integers[8]);
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value3*half10 + adj_value6*half20);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value4*half10 + adj_value7*half20);
    const s_t pulled02 = weight*(adj_value2*half00 + adj_value5*half10 + adj_value8*half20);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value3*half11 + adj_value6*half21);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value4*half11 + adj_value7*half21);
    const s_t pulled12 = weight*(adj_value2*half01 + adj_value5*half11 + adj_value8*half21);
    const s_t pulled20 = weight*(adj_value0*half02 + adj_value3*half12 + adj_value6*half22);
    const s_t pulled21 = weight*(adj_value1*half02 + adj_value4*half12 + adj_value7*half22);
    const s_t pulled22 = weight*(adj_value2*half02 + adj_value5*half12 + adj_value8*half22);
    const s_t w_t0 = mu*pulled11;
    const s_t w_t1 = mu*pulled22;
    const s_t w_t2 = lmbda + s_t(2)*mu;
    const s_t w_t3 = mu*pulled00;
    w[0] = pulled00*w_t2 + w_t0 + w_t1;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled02 + mu*pulled20;
    w[3] = lmbda*pulled10 + mu*pulled01;
    w[4] = pulled11*w_t2 + w_t1 + w_t3;
    w[5] = lmbda*pulled12 + mu*pulled21;
    w[6] = lmbda*pulled20 + mu*pulled02;
    w[7] = lmbda*pulled21 + mu*pulled12;
    w[8] = pulled22*w_t2 + w_t0 + w_t3;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet4_gradient_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_gradient_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_gradient_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_linear_elasticity_tet4_gradient_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_gradient_a_msoa");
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
  {71, 69, 1, 0, 0, 0, 0, 0},
  {71, 69, 1, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tet4_apply_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet4_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet4_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 9;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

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
    const s_t *bh_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet4_affine_apply_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[9]) const {
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t adj_value4 = g[4];
    const s_t adj_value5 = g[5];
    const s_t adj_value6 = g[6];
    const s_t adj_value7 = g[7];
    const s_t adj_value8 = g[8];
    const s_t weight = ((s_t(1) / s_t(6)))/g[9];
    const s_t half00 = adj_value0*s_t(integers[0]) + adj_value3*s_t(integers[3]) + adj_value6*s_t(integers[6]);
    const s_t half01 = adj_value1*s_t(integers[0]) + adj_value4*s_t(integers[3]) + adj_value7*s_t(integers[6]);
    const s_t half02 = adj_value2*s_t(integers[0]) + adj_value5*s_t(integers[3]) + adj_value8*s_t(integers[6]);
    const s_t half10 = adj_value0*s_t(integers[1]) + adj_value3*s_t(integers[4]) + adj_value6*s_t(integers[7]);
    const s_t half11 = adj_value1*s_t(integers[1]) + adj_value4*s_t(integers[4]) + adj_value7*s_t(integers[7]);
    const s_t half12 = adj_value2*s_t(integers[1]) + adj_value5*s_t(integers[4]) + adj_value8*s_t(integers[7]);
    const s_t half20 = adj_value0*s_t(integers[2]) + adj_value3*s_t(integers[5]) + adj_value6*s_t(integers[8]);
    const s_t half21 = adj_value1*s_t(integers[2]) + adj_value4*s_t(integers[5]) + adj_value7*s_t(integers[8]);
    const s_t half22 = adj_value2*s_t(integers[2]) + adj_value5*s_t(integers[5]) + adj_value8*s_t(integers[8]);
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value3*half10 + adj_value6*half20);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value4*half10 + adj_value7*half20);
    const s_t pulled02 = weight*(adj_value2*half00 + adj_value5*half10 + adj_value8*half20);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value3*half11 + adj_value6*half21);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value4*half11 + adj_value7*half21);
    const s_t pulled12 = weight*(adj_value2*half01 + adj_value5*half11 + adj_value8*half21);
    const s_t pulled20 = weight*(adj_value0*half02 + adj_value3*half12 + adj_value6*half22);
    const s_t pulled21 = weight*(adj_value1*half02 + adj_value4*half12 + adj_value7*half22);
    const s_t pulled22 = weight*(adj_value2*half02 + adj_value5*half12 + adj_value8*half22);
    const s_t w_t0 = mu*pulled11;
    const s_t w_t1 = mu*pulled22;
    const s_t w_t2 = lmbda + s_t(2)*mu;
    const s_t w_t3 = mu*pulled00;
    w[0] = pulled00*w_t2 + w_t0 + w_t1;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled02 + mu*pulled20;
    w[3] = lmbda*pulled10 + mu*pulled01;
    w[4] = pulled11*w_t2 + w_t1 + w_t3;
    w[5] = lmbda*pulled12 + mu*pulled21;
    w[6] = lmbda*pulled20 + mu*pulled02;
    w[7] = lmbda*pulled21 + mu*pulled12;
    w[8] = pulled22*w_t2 + w_t0 + w_t3;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet4_apply_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.h[2] = (const double *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_apply_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.h[2] = (const float *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_apply_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_linear_elasticity_tet4_apply_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.h[2] = (const double *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.h[2] = (const float *)hz;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_apply_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet4_hessian_diag_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 4;
  static constexpr int NI = 0;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 4;
  static constexpr int NW = 9;
  static constexpr bool UNIFORM = true;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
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
    s_t *bout_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet4_affine_hessian_diag_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bout_streams);
  }

  static __host__ __device__ constexpr int entry(const int c) {
    constexpr int at[NO] = {0, 4, 8};
    return at[c];
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[9]) const {
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t adj_value4 = g[4];
    const s_t adj_value5 = g[5];
    const s_t adj_value6 = g[6];
    const s_t adj_value7 = g[7];
    const s_t adj_value8 = g[8];
    const s_t weight = ((s_t(1) / s_t(6)))/g[9];
    const s_t half00 = adj_value0*s_t(integers[0]) + adj_value3*s_t(integers[3]) + adj_value6*s_t(integers[6]);
    const s_t half01 = adj_value1*s_t(integers[0]) + adj_value4*s_t(integers[3]) + adj_value7*s_t(integers[6]);
    const s_t half02 = adj_value2*s_t(integers[0]) + adj_value5*s_t(integers[3]) + adj_value8*s_t(integers[6]);
    const s_t half10 = adj_value0*s_t(integers[1]) + adj_value3*s_t(integers[4]) + adj_value6*s_t(integers[7]);
    const s_t half11 = adj_value1*s_t(integers[1]) + adj_value4*s_t(integers[4]) + adj_value7*s_t(integers[7]);
    const s_t half12 = adj_value2*s_t(integers[1]) + adj_value5*s_t(integers[4]) + adj_value8*s_t(integers[7]);
    const s_t half20 = adj_value0*s_t(integers[2]) + adj_value3*s_t(integers[5]) + adj_value6*s_t(integers[8]);
    const s_t half21 = adj_value1*s_t(integers[2]) + adj_value4*s_t(integers[5]) + adj_value7*s_t(integers[8]);
    const s_t half22 = adj_value2*s_t(integers[2]) + adj_value5*s_t(integers[5]) + adj_value8*s_t(integers[8]);
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value3*half10 + adj_value6*half20);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value4*half10 + adj_value7*half20);
    const s_t pulled02 = weight*(adj_value2*half00 + adj_value5*half10 + adj_value8*half20);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value3*half11 + adj_value6*half21);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value4*half11 + adj_value7*half21);
    const s_t pulled12 = weight*(adj_value2*half01 + adj_value5*half11 + adj_value8*half21);
    const s_t pulled20 = weight*(adj_value0*half02 + adj_value3*half12 + adj_value6*half22);
    const s_t pulled21 = weight*(adj_value1*half02 + adj_value4*half12 + adj_value7*half22);
    const s_t pulled22 = weight*(adj_value2*half02 + adj_value5*half12 + adj_value8*half22);
    const s_t w_t0 = mu*pulled11;
    const s_t w_t1 = mu*pulled22;
    const s_t w_t2 = lmbda + s_t(2)*mu;
    const s_t w_t3 = mu*pulled00;
    w[0] = pulled00*w_t2 + w_t0 + w_t1;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled02 + mu*pulled20;
    w[3] = lmbda*pulled10 + mu*pulled01;
    w[4] = pulled11*w_t2 + w_t1 + w_t3;
    w[5] = lmbda*pulled12 + mu*pulled21;
    w[6] = lmbda*pulled20 + mu*pulled02;
    w[7] = lmbda*pulled21 + mu*pulled12;
    w[8] = pulled22*w_t2 + w_t0 + w_t3;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet4_hessian_diag_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)out0;
        kernel.out_components[1] = (double *)out1;
        kernel.out_components[2] = (double *)out2;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_diag_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)out0;
        kernel.out_components[1] = (float *)out1;
        kernel.out_components[2] = (float *)out2;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_diag_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_diag_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_linear_elasticity_tet4_hessian_diag_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_diag_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_diag_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 4;
  static constexpr int NI = 0;
  static constexpr int NO = 6;
  static constexpr int NG = 10;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 9;
  static constexpr bool UNIFORM = true;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = true;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;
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
    s_t *bout_streams[24];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 6; ++d) bout_streams[shape * 6 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet4_affine_hessian_block_diag_sym_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bout_streams);
  }

  static __host__ __device__ constexpr int entry(const int c) {
    constexpr int at[NO] = {0, 1, 2, 4, 5, 8};
    return at[c];
  }

  __device__ __forceinline__ void weight(const s_t (&g)[NG + 1], const signed char *const integers, s_t (&w)[9]) const {
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t adj_value4 = g[4];
    const s_t adj_value5 = g[5];
    const s_t adj_value6 = g[6];
    const s_t adj_value7 = g[7];
    const s_t adj_value8 = g[8];
    const s_t weight = ((s_t(1) / s_t(6)))/g[9];
    const s_t half00 = adj_value0*s_t(integers[0]) + adj_value3*s_t(integers[3]) + adj_value6*s_t(integers[6]);
    const s_t half01 = adj_value1*s_t(integers[0]) + adj_value4*s_t(integers[3]) + adj_value7*s_t(integers[6]);
    const s_t half02 = adj_value2*s_t(integers[0]) + adj_value5*s_t(integers[3]) + adj_value8*s_t(integers[6]);
    const s_t half10 = adj_value0*s_t(integers[1]) + adj_value3*s_t(integers[4]) + adj_value6*s_t(integers[7]);
    const s_t half11 = adj_value1*s_t(integers[1]) + adj_value4*s_t(integers[4]) + adj_value7*s_t(integers[7]);
    const s_t half12 = adj_value2*s_t(integers[1]) + adj_value5*s_t(integers[4]) + adj_value8*s_t(integers[7]);
    const s_t half20 = adj_value0*s_t(integers[2]) + adj_value3*s_t(integers[5]) + adj_value6*s_t(integers[8]);
    const s_t half21 = adj_value1*s_t(integers[2]) + adj_value4*s_t(integers[5]) + adj_value7*s_t(integers[8]);
    const s_t half22 = adj_value2*s_t(integers[2]) + adj_value5*s_t(integers[5]) + adj_value8*s_t(integers[8]);
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value3*half10 + adj_value6*half20);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value4*half10 + adj_value7*half20);
    const s_t pulled02 = weight*(adj_value2*half00 + adj_value5*half10 + adj_value8*half20);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value3*half11 + adj_value6*half21);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value4*half11 + adj_value7*half21);
    const s_t pulled12 = weight*(adj_value2*half01 + adj_value5*half11 + adj_value8*half21);
    const s_t pulled20 = weight*(adj_value0*half02 + adj_value3*half12 + adj_value6*half22);
    const s_t pulled21 = weight*(adj_value1*half02 + adj_value4*half12 + adj_value7*half22);
    const s_t pulled22 = weight*(adj_value2*half02 + adj_value5*half12 + adj_value8*half22);
    const s_t w_t0 = mu*pulled11;
    const s_t w_t1 = mu*pulled22;
    const s_t w_t2 = lmbda + s_t(2)*mu;
    const s_t w_t3 = mu*pulled00;
    w[0] = pulled00*w_t2 + w_t0 + w_t1;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled02 + mu*pulled20;
    w[3] = lmbda*pulled10 + mu*pulled01;
    w[4] = pulled11*w_t2 + w_t1 + w_t3;
    w[5] = lmbda*pulled12 + mu*pulled21;
    w[6] = lmbda*pulled20 + mu*pulled02;
    w[7] = lmbda*pulled21 + mu*pulled12;
    w[8] = pulled22*w_t2 + w_t0 + w_t3;
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa(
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
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)out0;
        kernel.out_components[1] = (double *)out1;
        kernel.out_components[2] = (double *)out2;
        kernel.out_components[3] = (double *)out3;
        kernel.out_components[4] = (double *)out4;
        kernel.out_components[5] = (double *)out5;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroTetrahedron, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)out0;
        kernel.out_components[1] = (float *)out1;
        kernel.out_components[2] = (float *)out2;
        kernel.out_components[3] = (float *)out3;
        kernel.out_components[4] = (float *)out4;
        kernel.out_components[5] = (float *)out5;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_linear_elasticity_tet4_hessian_block_diag_sym_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 6;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        kernel.out_components[3] = (double *)values + 3;
        kernel.out_components[4] = (double *)values + 4;
        kernel.out_components[5] = (double *)values + 5;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet4_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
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
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 6;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        kernel.out_components[3] = (float *)values + 3;
        kernel.out_components[4] = (float *)values + 4;
        kernel.out_components[5] = (float *)values + 5;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet4_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename s_t>
struct linear_elasticity_tet4_hessian_bsr_a_msoa_pairs {
  using scalar = s_t;
  static constexpr int NC = 3;
  static constexpr int NS = 4;
  static constexpr int NG = 10;

  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;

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
    const s_t adj_value0 = g[0];
    const s_t adj_value1 = g[1];
    const s_t adj_value2 = g[2];
    const s_t adj_value3 = g[3];
    const s_t adj_value4 = g[4];
    const s_t adj_value5 = g[5];
    const s_t adj_value6 = g[6];
    const s_t adj_value7 = g[7];
    const s_t adj_value8 = g[8];
    const s_t weight = pow_m1(g[9]);
    const s_t half00 = adj_value0*of_pair[0] + adj_value3*of_pair[3] + adj_value6*of_pair[6];
    const s_t half01 = adj_value1*of_pair[0] + adj_value4*of_pair[3] + adj_value7*of_pair[6];
    const s_t half02 = adj_value2*of_pair[0] + adj_value5*of_pair[3] + adj_value8*of_pair[6];
    const s_t half10 = adj_value0*of_pair[1] + adj_value3*of_pair[4] + adj_value6*of_pair[7];
    const s_t half11 = adj_value1*of_pair[1] + adj_value4*of_pair[4] + adj_value7*of_pair[7];
    const s_t half12 = adj_value2*of_pair[1] + adj_value5*of_pair[4] + adj_value8*of_pair[7];
    const s_t half20 = adj_value0*of_pair[2] + adj_value3*of_pair[5] + adj_value6*of_pair[8];
    const s_t half21 = adj_value1*of_pair[2] + adj_value4*of_pair[5] + adj_value7*of_pair[8];
    const s_t half22 = adj_value2*of_pair[2] + adj_value5*of_pair[5] + adj_value8*of_pair[8];
    const s_t pulled00 = weight*(adj_value0*half00 + adj_value3*half10 + adj_value6*half20);
    const s_t pulled01 = weight*(adj_value1*half00 + adj_value4*half10 + adj_value7*half20);
    const s_t pulled02 = weight*(adj_value2*half00 + adj_value5*half10 + adj_value8*half20);
    const s_t pulled10 = weight*(adj_value0*half01 + adj_value3*half11 + adj_value6*half21);
    const s_t pulled11 = weight*(adj_value1*half01 + adj_value4*half11 + adj_value7*half21);
    const s_t pulled12 = weight*(adj_value2*half01 + adj_value5*half11 + adj_value8*half21);
    const s_t pulled20 = weight*(adj_value0*half02 + adj_value3*half12 + adj_value6*half22);
    const s_t pulled21 = weight*(adj_value1*half02 + adj_value4*half12 + adj_value7*half22);
    const s_t pulled22 = weight*(adj_value2*half02 + adj_value5*half12 + adj_value8*half22);
    const s_t w_t0 = mu*pulled11;
    const s_t w_t1 = mu*pulled22;
    const s_t w_t2 = lmbda + s_t(2)*mu;
    const s_t w_t3 = mu*pulled00;
    w[0] = pulled00*w_t2 + w_t0 + w_t1;
    w[1] = lmbda*pulled01 + mu*pulled10;
    w[2] = lmbda*pulled02 + mu*pulled20;
    w[3] = lmbda*pulled10 + mu*pulled01;
    w[4] = pulled11*w_t2 + w_t1 + w_t3;
    w[5] = lmbda*pulled12 + mu*pulled21;
    w[6] = lmbda*pulled20 + mu*pulled02;
    w[7] = lmbda*pulled21 + mu*pulled12;
    w[8] = pulled22*w_t2 + w_t0 + w_t3;
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet4_hessian_bsr_macro_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            sfem::codegen::linear_elasticity_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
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
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroTetrahedron>(kernel, nelements, level, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_bsr_macro_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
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
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroTetrahedron>(kernel, nelements, level, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_bsr_macro_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tet4_hessian_bsr_a_msoa_pairs<float> kernel{};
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
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroTetrahedron>(kernel, nelements, level, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_bsr_macro_a_msoa");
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

extern "C" int cu_linear_elasticity_tet4_hessian_bsr_a_msoa(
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
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      switch (values_bytes) {
        case (int)sizeof(double): {
            sfem::codegen::linear_elasticity_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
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
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_bsr_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tet4_hessian_bsr_a_msoa_pairs<double> kernel{};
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
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tet4_hessian_bsr_a_msoa_pairs<float> kernel{};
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
            kernel.lmbda = lmbda;
            kernel.mu = mu;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("linear_elasticity_tet4_hessian_bsr_a_msoa");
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
