#include <type_traits>
#include <cuda_runtime.h>
#include "linear_elasticity_d3_simplex_local.cuh"
#include "linear_elasticity_d3_simplex_hessian.cuh"
#include "quad_tet_q4.cuh"
#include "tet10_q4.cuh"
#include "quad_tet_q11.cuh"
#include "tet10_q11.cuh"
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

static const KernelDiagnostics linear_elasticity_tet10_objective_soa_diagnostics_data = {
  "linear_elasticity_tet10_objective_soa",
  "TET10",
  3,
  11,
  10,
  16,
  4,
  10,
  330,
  11,
  2,
  30,
  0,
  0,
  0,
  1,
  1,
  {658, 721, 1, 0, 0, 0, 0, 0},
  {3751, 4389, 11, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tet10_objective_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet10_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct linear_elasticity_tet10_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 10;
  static constexpr int NI = ALONG ? 6 : 3;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 3 : 1;
  static constexpr int NG = 10;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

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
    const s_t *bu_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][(ALONG ? 3 : 0) + d];
    }
    linear_elasticity_d3_simplex_tet10_affine_objective_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bu_streams, bh_streams, ALONG ? 2 : 1, at_the_state, (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_objective_steps_a_msoa(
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
          sfem::codegen::linear_elasticity_tet10_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, double, false> kernel{};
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
          return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_a_msoa");
        }
        sfem::codegen::linear_elasticity_tet10_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tet10_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, float, false> kernel{};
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
          return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_a_msoa");
        }
        sfem::codegen::linear_elasticity_tet10_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_objective_steps_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct linear_elasticity_tet10_objective_steps_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 11;
  static constexpr int NS = 10;
  static constexpr int NI = ALONG ? 9 : 6;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 0 : 1;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = ALONG ? 0 : 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[3 + d] = u[d][node * u_stride];
    if constexpr (ALONG) {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[(ALONG ? 6 : 3) + d] = h[d][node * h_stride];
    }
  }

  template <int S>
  __device__ __forceinline__ void energies(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const to) const {
    const s_t at_the_state[2] = {s_t(0), s_t(0)};
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_y();
    const s_t *const isoparametric_grad_ref_z = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tet_q11<s_t>::q_weight();
    const s_t *bu_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    const s_t *bh_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][(ALONG ? 6 : 3) + d];
    }
    s_t bcoordinate_data[NS * ND];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < ND; ++d) bcoordinate_data[shape * ND + d] = in[shape][d];
    }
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    s_t J00_values;
    s_t J01_values;
    s_t J02_values;
    s_t J10_values;
    s_t J11_values;
    s_t J12_values;
    s_t J20_values;
    s_t J21_values;
    s_t J22_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J02_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
      J12_values = s_t(0);
      J20_values = s_t(0);
      J21_values = s_t(0);
      J22_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      const s_t g2 = isoparametric_grad_ref_z[q * NS + shape];
      {
        J00_values += bcoordinate_data[3 * shape] * g0;
        J01_values += bcoordinate_data[3 * shape] * g1;
        J02_values += bcoordinate_data[3 * shape] * g2;
        J10_values += bcoordinate_data[3 * shape + 1] * g0;
        J11_values += bcoordinate_data[3 * shape + 1] * g1;
        J12_values += bcoordinate_data[3 * shape + 1] * g2;
        J20_values += bcoordinate_data[3 * shape + 2] * g0;
        J21_values += bcoordinate_data[3 * shape + 2] * g1;
        J22_values += bcoordinate_data[3 * shape + 2] * g2;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J02 = J02_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      const s_t J12 = J12_values;
      const s_t J20 = J20_values;
      const s_t J21 = J21_values;
      const s_t J22 = J22_values;
      geometry_jacobian_adjugate_and_determinant_3<s_t>(
          J00, J01, J02, J10, J11, J12, J20, J21, J22,
          badj_streams, bdet0, q);
    }
    }
    linear_elasticity_d3_simplex_objective_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z, isoparametric_q_weight, lmbda, mu, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_objective_steps_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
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
          sfem::codegen::linear_elasticity_tet10_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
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
          return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_i_msoa");
        }
        sfem::codegen::linear_elasticity_tet10_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_i_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::linear_elasticity_tet10_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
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
          return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_i_msoa");
        }
        sfem::codegen::linear_elasticity_tet10_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_objective_steps_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_objective_steps_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics linear_elasticity_tet10_gradient_soa_diagnostics_data = {
  "linear_elasticity_tet10_gradient_soa",
  "TET10",
  3,
  11,
  10,
  16,
  4,
  10,
  330,
  11,
  2,
  30,
  0,
  0,
  0,
  30,
  30,
  {410, 273, 1, 0, 0, 0, 0, 0},
  {3608, 4180, 11, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tet10_gradient_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet10_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 10;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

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
    const s_t *bu_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet10_affine_gradient_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_gradient_a_msoa(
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
        sfem::codegen::linear_elasticity_tet10_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_gradient_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_gradient_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_gradient_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 11;
  static constexpr int NS = 10;
  static constexpr int NI = 6;
  static constexpr int NO = 3;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t lmbda;
  s_t mu;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[3 + d] = u[d][node * u_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_y();
    const s_t *const isoparametric_grad_ref_z = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tet_q11<s_t>::q_weight();
    const s_t *bu_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    s_t *bout_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    s_t bcoordinate_data[NS * ND];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < ND; ++d) bcoordinate_data[shape * ND + d] = in[shape][d];
    }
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    s_t J00_values;
    s_t J01_values;
    s_t J02_values;
    s_t J10_values;
    s_t J11_values;
    s_t J12_values;
    s_t J20_values;
    s_t J21_values;
    s_t J22_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J02_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
      J12_values = s_t(0);
      J20_values = s_t(0);
      J21_values = s_t(0);
      J22_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      const s_t g2 = isoparametric_grad_ref_z[q * NS + shape];
      {
        J00_values += bcoordinate_data[3 * shape] * g0;
        J01_values += bcoordinate_data[3 * shape] * g1;
        J02_values += bcoordinate_data[3 * shape] * g2;
        J10_values += bcoordinate_data[3 * shape + 1] * g0;
        J11_values += bcoordinate_data[3 * shape + 1] * g1;
        J12_values += bcoordinate_data[3 * shape + 1] * g2;
        J20_values += bcoordinate_data[3 * shape + 2] * g0;
        J21_values += bcoordinate_data[3 * shape + 2] * g1;
        J22_values += bcoordinate_data[3 * shape + 2] * g2;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J02 = J02_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      const s_t J12 = J12_values;
      const s_t J20 = J20_values;
      const s_t J21 = J21_values;
      const s_t J22 = J22_values;
      geometry_jacobian_adjugate_and_determinant_3<s_t>(
          J00, J01, J02, J10, J11, J12, J20, J21, J22,
          badj_streams, bdet0, q);
    }
    }
    linear_elasticity_d3_simplex_gradient_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z, isoparametric_q_weight, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_gradient_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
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
        void *const RSTR outz,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet10_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_gradient_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_gradient_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_gradient_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics linear_elasticity_tet10_apply_soa_diagnostics_data = {
  "linear_elasticity_tet10_apply_soa",
  "TET10",
  3,
  11,
  10,
  16,
  4,
  10,
  330,
  11,
  2,
  0,
  30,
  0,
  0,
  30,
  30,
  {410, 273, 1, 0, 0, 0, 0, 0},
  {3608, 4180, 11, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_linear_elasticity_tet10_apply_soa_diagnostics(void) {
  return &sfem::codegen::linear_elasticity_tet10_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NS = 10;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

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
    const s_t *bh_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet10_affine_apply_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_apply_a_msoa(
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
        sfem::codegen::linear_elasticity_tet10_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_apply_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_apply_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 11;
  static constexpr int NS = 10;
  static constexpr int NI = 6;
  static constexpr int NO = 3;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t lmbda;
  s_t mu;
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[3 + d] = h[d][node * h_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_y();
    const s_t *const isoparametric_grad_ref_z = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tet_q11<s_t>::q_weight();
    const s_t *bh_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    s_t *bout_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    s_t bcoordinate_data[NS * ND];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < ND; ++d) bcoordinate_data[shape * ND + d] = in[shape][d];
    }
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    s_t J00_values;
    s_t J01_values;
    s_t J02_values;
    s_t J10_values;
    s_t J11_values;
    s_t J12_values;
    s_t J20_values;
    s_t J21_values;
    s_t J22_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J02_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
      J12_values = s_t(0);
      J20_values = s_t(0);
      J21_values = s_t(0);
      J22_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      const s_t g2 = isoparametric_grad_ref_z[q * NS + shape];
      {
        J00_values += bcoordinate_data[3 * shape] * g0;
        J01_values += bcoordinate_data[3 * shape] * g1;
        J02_values += bcoordinate_data[3 * shape] * g2;
        J10_values += bcoordinate_data[3 * shape + 1] * g0;
        J11_values += bcoordinate_data[3 * shape + 1] * g1;
        J12_values += bcoordinate_data[3 * shape + 1] * g2;
        J20_values += bcoordinate_data[3 * shape + 2] * g0;
        J21_values += bcoordinate_data[3 * shape + 2] * g1;
        J22_values += bcoordinate_data[3 * shape + 2] * g2;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J02 = J02_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      const s_t J12 = J12_values;
      const s_t J20 = J20_values;
      const s_t J21 = J21_values;
      const s_t J22 = J22_values;
      geometry_jacobian_adjugate_and_determinant_3<s_t>(
          J00, J01, J02, J10, J11, J12, J20, J21, J22,
          badj_streams, bdet0, q);
    }
    }
    linear_elasticity_d3_simplex_apply_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z, isoparametric_q_weight, lmbda, mu, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_apply_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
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
        void *const RSTR outz,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet10_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_apply_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_apply_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_apply_i_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_hessian_diag_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 10;
  static constexpr int NI = 0;
  static constexpr int NO = 3;
  static constexpr int NG = 10;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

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
    s_t *bout_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet10_affine_hessian_diag_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_hessian_diag_a_msoa(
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
        sfem::codegen::linear_elasticity_tet10_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_diag_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_diag_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_hessian_diag_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 10;
  static constexpr int NI = 0;
  static constexpr int NO = 6;
  static constexpr int NG = 10;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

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
    s_t *bout_streams[60];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 6; ++d) bout_streams[shape * 6 + d] = &out[shape][d];
    }
    linear_elasticity_d3_simplex_tet10_affine_hessian_block_diag_sym_block<s_t, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, lmbda, mu, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_hessian_block_diag_sym_a_msoa(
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
        sfem::codegen::linear_elasticity_tet10_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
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
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_hessian_block_diag_sym_a_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct linear_elasticity_tet10_hessian_diag_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int ND = 3;
  static constexpr int NQ = 11;
  static constexpr int NS = 10;
  static constexpr int NI = 3;
  static constexpr int NO = 3;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t lmbda;
  s_t mu;
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_y();
    const s_t *const isoparametric_grad_ref_z = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tet_q11<s_t>::q_weight();
    s_t *bout_streams[30];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    s_t bcoordinate_data[NS * ND];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < ND; ++d) bcoordinate_data[shape * ND + d] = in[shape][d];
    }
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    s_t J00_values;
    s_t J01_values;
    s_t J02_values;
    s_t J10_values;
    s_t J11_values;
    s_t J12_values;
    s_t J20_values;
    s_t J21_values;
    s_t J22_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J02_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
      J12_values = s_t(0);
      J20_values = s_t(0);
      J21_values = s_t(0);
      J22_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      const s_t g2 = isoparametric_grad_ref_z[q * NS + shape];
      {
        J00_values += bcoordinate_data[3 * shape] * g0;
        J01_values += bcoordinate_data[3 * shape] * g1;
        J02_values += bcoordinate_data[3 * shape] * g2;
        J10_values += bcoordinate_data[3 * shape + 1] * g0;
        J11_values += bcoordinate_data[3 * shape + 1] * g1;
        J12_values += bcoordinate_data[3 * shape + 1] * g2;
        J20_values += bcoordinate_data[3 * shape + 2] * g0;
        J21_values += bcoordinate_data[3 * shape + 2] * g1;
        J22_values += bcoordinate_data[3 * shape + 2] * g2;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J02 = J02_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      const s_t J12 = J12_values;
      const s_t J20 = J20_values;
      const s_t J21 = J21_values;
      const s_t J22 = J22_values;
      geometry_jacobian_adjugate_and_determinant_3<s_t>(
          J00, J01, J02, J10, J11, J12, J20, J21, J22,
          badj_streams, bdet0, q);
    }
    }
    linear_elasticity_d3_simplex_hessian_diag_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z, isoparametric_q_weight, lmbda, mu, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_linear_elasticity_tet10_hessian_diag_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t lmbda,
        const real_t mu,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::linear_elasticity_tet10_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_diag_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::linear_elasticity_tet10_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<10>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_diag_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_hessian_diag_i_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename s_t>
struct linear_elasticity_tet10_hessian_bsr_a_msoa_pairs {
  using scalar = s_t;
  static constexpr int NC = 3;
  static constexpr int NS = 10;
  static constexpr int NG = 10;

  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t lmbda;
  s_t mu;

  // The place of node k in the connectivity.
  static __device__ __forceinline__ int place(const int k) {
    static constexpr __constant__ int at[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    return at[k];
  }

  // The integrals of d_i(phi_a) d_j(phi_b) over the reference element, by i and then j.
  static __device__ __forceinline__ const s_t *integrals(const int a, const int b) {
    static constexpr __constant__ s_t of_pair[NS * NS][9] = {
        {s_t(1) / 10, s_t(1) / 10, s_t(1) / 10, s_t(1) / 10, s_t(1) / 10, s_t(1) / 10, s_t(1) / 10, s_t(1) / 10, s_t(1) / 10},
        {s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0)},
        {s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0)},
        {s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30},
        {s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30},
        {s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0)},
        {s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30},
        {s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15},
        {s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(1) / 30},
        {s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(1) / 30},
        {s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(1) / 10, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(-2) / 15, s_t(-1) / 10, s_t(-1) / 10, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(-1) / 30, s_t(1) / 10, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(1) / 30, s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(-1) / 30, s_t(0), s_t(1) / 10, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(-1) / 30, s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 10, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(1) / 10, s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(-1) / 10, s_t(-2) / 15, s_t(-1) / 10, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(1) / 10, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(1) / 30},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 10},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(-1) / 30, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(1) / 30},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 10, s_t(-1) / 10, s_t(-2) / 15},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 10, s_t(0), s_t(-1) / 30},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 10, s_t(-1) / 30},
        {s_t(-2) / 15, s_t(-2) / 15, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30},
        {s_t(-2) / 15, s_t(0), s_t(0), s_t(-1) / 10, s_t(0), s_t(0), s_t(-1) / 10, s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30},
        {s_t(4) / 15, s_t(2) / 15, s_t(2) / 15, s_t(2) / 15, s_t(4) / 15, s_t(4) / 15, s_t(2) / 15, s_t(4) / 15, s_t(4) / 15},
        {s_t(0), s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-4) / 15, s_t(0), s_t(-2) / 15, s_t(-4) / 15, s_t(0)},
        {s_t(0), s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15},
        {s_t(0), s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0)},
        {s_t(0), s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(-4) / 15, s_t(-2) / 15, s_t(0), s_t(-4) / 15},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-2) / 15},
        {s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0)},
        {s_t(-1) / 30, s_t(0), s_t(0), s_t(1) / 10, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(1) / 10, s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(-2) / 15, s_t(-4) / 15, s_t(-4) / 15, s_t(0), s_t(0), s_t(0)},
        {s_t(4) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(4) / 15, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(-4) / 15, s_t(-2) / 15, s_t(-4) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(0), s_t(0), s_t(0)},
        {s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(4) / 15, s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(2) / 15, s_t(4) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(0), s_t(0)},
        {s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-2) / 15, s_t(-2) / 15, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30},
        {s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0)},
        {s_t(0), s_t(-1) / 10, s_t(0), s_t(0), s_t(-2) / 15, s_t(0), s_t(0), s_t(-1) / 10, s_t(0)},
        {s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 30},
        {s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(0), s_t(0), s_t(2) / 15, s_t(2) / 15},
        {s_t(-4) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(0), s_t(0), s_t(-4) / 15, s_t(-2) / 15, s_t(0)},
        {s_t(4) / 15, s_t(2) / 15, s_t(4) / 15, s_t(2) / 15, s_t(4) / 15, s_t(2) / 15, s_t(4) / 15, s_t(2) / 15, s_t(4) / 15},
        {s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(0), s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(2) / 15, s_t(0)},
        {s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(0), s_t(-2) / 15},
        {s_t(0), s_t(-2) / 15, s_t(-4) / 15, s_t(0), s_t(0), s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-4) / 15},
        {s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-1) / 30, s_t(-2) / 15, s_t(-2) / 15, s_t(-2) / 15},
        {s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(-1) / 10, s_t(0), s_t(0), s_t(-1) / 10, s_t(0), s_t(0), s_t(-2) / 15},
        {s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(0)},
        {s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(0), s_t(0), s_t(0)},
        {s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(0)},
        {s_t(4) / 15, s_t(4) / 15, s_t(2) / 15, s_t(4) / 15, s_t(4) / 15, s_t(2) / 15, s_t(2) / 15, s_t(2) / 15, s_t(4) / 15},
        {s_t(-4) / 15, s_t(0), s_t(-2) / 15, s_t(-4) / 15, s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(0)},
        {s_t(0), s_t(-4) / 15, s_t(-2) / 15, s_t(0), s_t(-4) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(0)},
        {s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(1) / 30},
        {s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 10, s_t(0), s_t(0)},
        {s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0)},
        {s_t(0), s_t(0), s_t(1) / 10, s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30},
        {s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(-4) / 15, s_t(-4) / 15},
        {s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(0), s_t(0), s_t(0), s_t(2) / 15, s_t(4) / 15, s_t(0)},
        {s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(0), s_t(-2) / 15},
        {s_t(-4) / 15, s_t(-4) / 15, s_t(-2) / 15, s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0)},
        {s_t(4) / 15, s_t(0), s_t(2) / 15, s_t(0), s_t(0), s_t(0), s_t(2) / 15, s_t(0), s_t(4) / 15},
        {s_t(0), s_t(4) / 15, s_t(2) / 15, s_t(0), s_t(0), s_t(0), s_t(0), s_t(2) / 15, s_t(2) / 15},
        {s_t(0), s_t(0), s_t(0), s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(1) / 30, s_t(1) / 30},
        {s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(-1) / 30, s_t(0), s_t(0), s_t(1) / 10, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(0), s_t(1) / 10, s_t(0), s_t(0), s_t(-1) / 30},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-2) / 15},
        {s_t(0), s_t(0), s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(4) / 15, s_t(2) / 15, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(-2) / 15, s_t(0), s_t(-2) / 15, s_t(-4) / 15, s_t(-2) / 15, s_t(-4) / 15},
        {s_t(0), s_t(0), s_t(0), s_t(-4) / 15, s_t(-4) / 15, s_t(-2) / 15, s_t(-2) / 15, s_t(-2) / 15, s_t(0)},
        {s_t(0), s_t(0), s_t(0), s_t(4) / 15, s_t(0), s_t(2) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15},
        {s_t(0), s_t(0), s_t(0), s_t(0), s_t(4) / 15, s_t(2) / 15, s_t(0), s_t(2) / 15, s_t(4) / 15},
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

extern "C" int cu_linear_elasticity_tet10_hessian_bsr_a_msoa(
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
            sfem::codegen::linear_elasticity_tet10_hessian_bsr_a_msoa_pairs<double> kernel{};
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
            return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_bsr_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tet10_hessian_bsr_a_msoa_pairs<double> kernel{};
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
            return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::linear_elasticity_tet10_hessian_bsr_a_msoa_pairs<float> kernel{};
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
            return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("linear_elasticity_tet10_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}


namespace sfem {
namespace codegen {

__host__ __device__ __forceinline__ void linear_elasticity_tet10_hessian_i_msoa_find_cols(
    const idx_t *const RSTR targets,
    const idx_t *const RSTR row,
    const int lenrow,
    idx_t *const RSTR ks) {
#pragma unroll(10)
  for (int d = 0; d < 10; ++d) {
    ks[d] = 0;
  }
  for (int k = 0; k < lenrow; ++k) {
#pragma unroll(10)
    for (int d = 0; d < 10; ++d) {
      ks[d] += row[k] < targets[d];
    }
  }
}

template <typename s_t, typename v_t>
__host__ __device__ __forceinline__ void linear_elasticity_tet10_hessian_i_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  static constexpr int NC = 3;
  static constexpr int NS = 10;
  count_t entries[NS * NS];
  idx_t ks[NS];
  bool has_row[NS];
  for (int i = 0; i < NS; ++i) {
    const idx_t dof_i = ev[i];
    const count_t row_begin = rowptr[dof_i];
    const int lenrow = (int)(rowptr[dof_i + 1] - row_begin);
    const idx_t *const RSTR cols = &colidx[row_begin];
    has_row[i] = lenrow > 0;
    linear_elasticity_tet10_hessian_i_msoa_find_cols(ev, cols, lenrow, ks);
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

template <typename s_t, typename v_t, typename g_t, int FORMAT>
__global__ void __launch_bounds__(sfem::cooperative::threads<11>(), sfem::cooperative::MIN_BLOCKS) linear_elasticity_tet10_hessian_i_msoa_assemble_impl(
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t lmbda,
    const s_t mu,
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
  static constexpr int NQ = 11;
  static constexpr int NS = 10;
  const g_t *const RSTR x = points[0];
  const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x();
  const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_y();
  const s_t *const isoparametric_grad_ref_z = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z();
  const s_t *const isoparametric_q_weight = sfem::codegen::quad_tet_q11<s_t>::q_weight();

  static_assert(FORMAT == 1,
                "this kernel has no scatter for the requested matrix format");
  static constexpr int NE = sfem::cooperative::ELEMENTS;
  __shared__ s_t T[NE][NQ][sfem::cooperative::n_packed<NC * ND>()];
  __shared__ s_t bcoordinate_data[NE][ND][NS];
  __shared__ idx_t ev[NE][NS];
  __shared__ count_t pos[NE][NS][NS];
  const s_t *const grad_ref[ND] = {isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z};
  const int le = threadIdx.x / NQ;
  const int q = threadIdx.x % NQ;
  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * NE;
  const ptrdiff_t element = first + le;
  const bool active = element < nelements;
  if (active) {
    for (int shape = q; shape < NS; shape += NQ) {
      const idx_t node = elements[shape][element];
      ev[le][shape] = node;
      for (int d = 0; d < ND; ++d) bcoordinate_data[le][d][shape] = s_t(points[d][node]);
    }
  }
  __syncthreads();
  // An element none of whose rows the graph has (a window of the rows) adds nothing.
  bool touches = false;
  if (active) {
    for (int shape = 0; shape < NS; ++shape) touches |= rowptr[ev[le][shape]] < rowptr[ev[le][shape] + 1];
  }
  if (active) {
    for (int shape = q; shape < NS; shape += NQ) {
      sfem::cooperative::row_map<NS>(ev[le], shape, rowptr, colidx, pos[le]);
    }
  }
  if (active && touches) {
    s_t adj[ND * ND];
    s_t det;
    sfem::cooperative::point_geometry<s_t, NS, ND>(bcoordinate_data[le], grad_ref, q, adj, det);
    linear_elasticity_d3_simplex_direct_hessian_reference_point_tangent<s_t, NQ, NS>(q, adj, det, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z, isoparametric_q_weight, lmbda, mu, T[le][q]);
  }
  __syncthreads();
  const int count = (int)(nelements - first < NE ? nelements - first : NE);
  sfem::cooperative::pair_blocks_bsr<s_t, v_t, NS, NQ, NC, ND>(count, T, grad_ref, pos, values);

}

} // namespace codegen
} // namespace sfem

extern "C" int cu_linear_elasticity_tet10_hessian_bsr_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t lmbda,
        const real_t mu,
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
            const int block_size = sfem::cooperative::threads<11>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::linear_elasticity_tet10_hessian_i_msoa_assemble_impl<double, double, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, lmbda, mu, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_i_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = sfem::cooperative::threads<11>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::linear_elasticity_tet10_hessian_i_msoa_assemble_impl<double, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, lmbda, mu, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_i_msoa_assemble_impl");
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
            const int block_size = sfem::cooperative::threads<11>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::linear_elasticity_tet10_hessian_i_msoa_assemble_impl<float, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, lmbda, mu, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_i_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("linear_elasticity_tet10_hessian_bsr_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

namespace sfem {
namespace codegen {

template <typename s_t, typename g_t>
__global__ void __launch_bounds__(sfem::cooperative::threads<11>(), sfem::cooperative::MIN_BLOCKS) linear_elasticity_tet10_hessian_i_msoa_block_diag_sym_impl(
    const ptrdiff_t nelements,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t lmbda,
    const s_t mu,
    s_t *const RSTR values) {
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 11;
  static constexpr int NS = 10;
  const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_x();
  const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_y();
  const s_t *const isoparametric_grad_ref_z = sfem::codegen::ref_tet10_q11<s_t>::grad_ref_z();
  const s_t *const isoparametric_q_weight = sfem::codegen::quad_tet_q11<s_t>::q_weight();

  static constexpr int NE = sfem::cooperative::ELEMENTS;
  __shared__ s_t T[NE][NQ][sfem::cooperative::n_packed<NC * ND>()];
  __shared__ s_t bcoordinate_data[NE][ND][NS];
  __shared__ idx_t ev[NE][NS];
  const s_t *const grad_ref[ND] = {isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z};
  const int le = threadIdx.x / NQ;
  const int q = threadIdx.x % NQ;
  const ptrdiff_t first = (ptrdiff_t)blockIdx.x * NE;
  const ptrdiff_t element = first + le;
  const bool active = element < nelements;
  if (active) {
    for (int shape = q; shape < NS; shape += NQ) {
      const idx_t node = elements[shape][element];
      ev[le][shape] = node;
      for (int d = 0; d < ND; ++d) bcoordinate_data[le][d][shape] = s_t(points[d][node]);
    }
  }
  __syncthreads();
  if (active) {
    s_t adj[ND * ND];
    s_t det;
    sfem::cooperative::point_geometry<s_t, NS, ND>(bcoordinate_data[le], grad_ref, q, adj, det);
    linear_elasticity_d3_simplex_direct_hessian_reference_point_tangent<s_t, NQ, NS>(q, adj, det, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_grad_ref_z, isoparametric_q_weight, lmbda, mu, T[le][q]);
  }
  __syncthreads();
  const int count = (int)(nelements - first < NE ? nelements - first : NE);
  sfem::cooperative::node_blocks_sym<s_t, NS, NQ, NC, ND>(count, T, grad_ref, ev, values);
}

} // namespace codegen
} // namespace sfem

extern "C" int cu_linear_elasticity_tet10_hessian_block_diag_sym_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t lmbda,
        const real_t mu,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = sfem::cooperative::threads<11>();
        const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
        sfem::codegen::linear_elasticity_tet10_hessian_i_msoa_block_diag_sym_impl<double, geom_t><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, elements, points, lmbda, mu, (double *)values);
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_i_msoa_block_diag_sym_impl");
    }
    case (int)sizeof(float): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = sfem::cooperative::threads<11>();
        const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
        sfem::codegen::linear_elasticity_tet10_hessian_i_msoa_block_diag_sym_impl<float, geom_t><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, elements, points, lmbda, mu, (float *)values);
        return sfem::codegen::launch_status("linear_elasticity_tet10_hessian_i_msoa_block_diag_sym_impl");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("linear_elasticity_tet10_hessian_block_diag_sym_i_msoa", -1, (int)scalar_bytes);
}
