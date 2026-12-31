#include <type_traits>
#include <cuda_runtime.h>
#include "saint_venant_kirchhoff_d3_tensor_product_local.cuh"
#include "saint_venant_kirchhoff_d3_tensor_product_hessian.cuh"
#include "line_p3_q4.cuh"
#include "quad_line_q4.cuh"
#include "line_p3_q5.cuh"
#include "quad_line_q5.cuh"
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

static const KernelDiagnostics saint_venant_kirchhoff_proteus_hex64_objective_soa_diagnostics_data = {
  "saint_venant_kirchhoff_proteus_hex64_objective_soa",
  "PROTEUS_HEX64",
  3,
  125,
  64,
  16,
  5,
  10,
  40,
  5,
  2,
  192,
  0,
  0,
  0,
  1,
  1,
  {16896, 20672, 64, 0, 0, 0, 0, 0},
  {40810, 49810, 125, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_saint_venant_kirchhoff_proteus_hex64_objective_soa_diagnostics(void) {
  return &sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int NI = ALONG ? 6 : 3;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 0 : 1;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
    const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
    const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][(ALONG ? 3 : 0) + d];
    }
    saint_venant_kirchhoff_d3_tensor_product_objective_block<s_t, NQ, NS>(0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, lmbda, mu, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, double, false> kernel{};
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
          for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa");
        }
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, float, false> kernel{};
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
          for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa");
        }
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa(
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
  return cu_saint_venant_kirchhoff_proteus_hex64_objective_steps_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value, sums, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    const s_t *bh_streams[192];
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
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
    coordinate_grad_ref + 2 * NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    saint_venant_kirchhoff_d3_tensor_product_objective_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, lmbda, mu, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa");
        }
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa");
        }
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa(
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
  return cu_saint_venant_kirchhoff_proteus_hex64_objective_steps_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, nsteps, steps, value, sums, nullptr, stream);
}

namespace sfem {
namespace codegen {

static const KernelDiagnostics saint_venant_kirchhoff_proteus_hex64_gradient_soa_diagnostics_data = {
  "saint_venant_kirchhoff_proteus_hex64_gradient_soa",
  "PROTEUS_HEX64",
  3,
  125,
  64,
  16,
  5,
  10,
  40,
  5,
  2,
  192,
  0,
  0,
  0,
  192,
  192,
  {18560, 22656, 64, 0, 0, 0, 0, 0},
  {43337, 53685, 125, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_saint_venant_kirchhoff_proteus_hex64_gradient_soa_diagnostics(void) {
  return &sfem::codegen::saint_venant_kirchhoff_proteus_hex64_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
    const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
    const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    saint_venant_kirchhoff_d3_tensor_product_gradient_block<s_t, NQ, NS>(0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_gradient_a_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_gradient_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_gradient_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_gradient_a_msoa(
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
  return cu_saint_venant_kirchhoff_proteus_hex64_gradient_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, lmbda, mu, u_stride, ux, uy, uz, out_stride, outx, outy, outz, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_gradient_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    s_t *bout_streams[192];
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
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
    coordinate_grad_ref + 2 * NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    saint_venant_kirchhoff_d3_tensor_product_gradient_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_gradient_i_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_gradient_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_gradient_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_gradient_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_gradient_i_msoa(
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
  return cu_saint_venant_kirchhoff_proteus_hex64_gradient_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, lmbda, mu, u_stride, ux, uy, uz, out_stride, outx, outy, outz, nullptr, stream);
}

namespace sfem {
namespace codegen {

static const KernelDiagnostics saint_venant_kirchhoff_proteus_hex64_apply_soa_diagnostics_data = {
  "saint_venant_kirchhoff_proteus_hex64_apply_soa",
  "PROTEUS_HEX64",
  3,
  125,
  64,
  16,
  5,
  10,
  40,
  5,
  2,
  192,
  192,
  0,
  0,
  192,
  192,
  {36352, 41472, 64, 0, 0, 0, 0, 0},
  {76107, 88455, 125, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_saint_venant_kirchhoff_proteus_hex64_apply_soa_diagnostics(void) {
  return &sfem::codegen::saint_venant_kirchhoff_proteus_hex64_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int NI = 6;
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
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
    const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
    const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    s_t *bout_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    saint_venant_kirchhoff_d3_tensor_product_apply_block<s_t, NQ, NS>(0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, lmbda, mu, bu_streams, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_apply_a_msoa_in_order(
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
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      #if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)
        {
          // The FP64 matrix units (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).
          const sfem::tensor_product::MatrixCoreAffineGeometry<geom_t> affine = {{g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0}};
          const double *const u[3] = {(const double *)ux, (const double *)uy, (const double *)uz};
          const double *const h[3] = {(const double *)hx, (const double *)hy, (const double *)hz};
          double *const out[3] = {(double *)outx, (double *)outy, (double *)outz};
          const int matrix_core_status = sfem::tensor_product::matrix_core_apply<sfem::codegen::ref_line_p3_q4<double>, sfem::codegen::quad_line_q4<double>, 4, 4, 3, false, sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_apply_point, geom_t>(
              nelements, elements, order, affine, nullptr, {{(double)lmbda, (double)mu}}, u_stride, u, h_stride, h, out_stride, out, (cudaStream_t)stream);
          if (matrix_core_status != sfem::tensor_product::MATRIX_CORE_DECLINED) return matrix_core_status;
        }
      #endif
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_apply_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_apply_a_msoa(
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
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        void *const stream
) {
  return cu_saint_venant_kirchhoff_proteus_hex64_apply_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_apply_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
  static constexpr int NI = 9;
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
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[3 + d] = u[d][node * u_stride];
#pragma unroll
    for (int d = 0; d < NC; ++d) in[6 + d] = h[d][node * h_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    const s_t *bh_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bh_streams[shape * 3 + d] = &in[shape][6 + d];
    }
    s_t *bout_streams[192];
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
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
    coordinate_grad_ref + 2 * NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    saint_venant_kirchhoff_d3_tensor_product_apply_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, lmbda, mu, bu_streams, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_apply_i_msoa_in_order(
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
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
      #if defined(SFEM_ENABLE_HIP) || defined(__CUDACC__)
        {
          // The FP64 matrix units (`sfem_cuda_TensorProductMatrixCoreApply.cuh`).
          const sfem::tensor_product::MatrixCoreAffineGeometry<geom_t> affine = {};
          const double *const u[3] = {(const double *)ux, (const double *)uy, (const double *)uz};
          const double *const h[3] = {(const double *)hx, (const double *)hy, (const double *)hz};
          double *const out[3] = {(double *)outx, (double *)outy, (double *)outz};
          const int matrix_core_status = sfem::tensor_product::matrix_core_apply<sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, 4, 5, 3, true, sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_apply_point, geom_t>(
              nelements, elements, order, affine, points, {{(double)lmbda, (double)mu}}, u_stride, u, h_stride, h, out_stride, out, (cudaStream_t)stream);
          if (matrix_core_status != sfem::tensor_product::MATRIX_CORE_DECLINED) return matrix_core_status;
        }
      #endif
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        kernel.out_components[2] = (double *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_apply_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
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
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        kernel.out_components[2] = (float *)outz;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_apply_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_apply_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_apply_i_msoa(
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
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const RSTR outz,
        void *const stream
) {
  return cu_saint_venant_kirchhoff_proteus_hex64_apply_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, lmbda, mu, u_stride, ux, uy, uz, h_stride, hx, hy, hz, out_stride, outx, outy, outz, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_hessian_diag_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
    const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
    const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bout_streams[shape * 3 + d] = &out[shape][d];
    }
    saint_venant_kirchhoff_d3_tensor_product_hessian_diag_block<s_t, NQ, NS>(0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_diag_a_msoa_in_order(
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
        void *const RSTR values,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_hessian_diag_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_hessian_diag_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_hessian_diag_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_diag_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_diag_a_msoa(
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
        void *const RSTR values,
        void *const stream
) {
  return cu_saint_venant_kirchhoff_proteus_hex64_hessian_diag_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, lmbda, mu, u_stride, ux, uy, uz, values, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int NQ = 64;
  static constexpr int NS = 64;
  static constexpr int NI = 3;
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
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const affine_shape_1d = sfem::codegen::ref_line_p3_q4<s_t>::shape_1d();
    const s_t *const affine_grad_1d = sfem::codegen::ref_line_p3_q4<s_t>::grad_1d();
    const s_t *const affine_q_weight_1d = sfem::codegen::quad_line_q4<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[384];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 6; ++d) bout_streams[shape * 6 + d] = &out[shape][d];
    }
    saint_venant_kirchhoff_d3_tensor_product_hessian_block_diag_sym_block<s_t, NQ, NS>(0, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, affine_shape_1d, affine_grad_1d, affine_q_weight_1d, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_a_msoa_in_order(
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
        void *const RSTR values,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
        kernel.lmbda = lmbda;
        kernel.mu = mu;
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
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
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
        kernel.lmbda = lmbda;
        kernel.mu = mu;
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
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_a_msoa(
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
        void *const RSTR values,
        void *const stream
) {
  return cu_saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_adj0, g_adj1, g_adj2, g_adj3, g_adj4, g_adj5, g_adj6, g_adj7, g_adj8, g_det0, lmbda, mu, u_stride, ux, uy, uz, values, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct saint_venant_kirchhoff_proteus_hex64_hessian_diag_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 3;
  static constexpr int ND = 3;
  static constexpr int NQ = 125;
  static constexpr int NS = 64;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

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
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p3_q5<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p3_q5<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q5<s_t>::q_weight_1d();
    const s_t *bu_streams[192];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 3; ++d) bu_streams[shape * 3 + d] = &in[shape][3 + d];
    }
    s_t *bout_streams[192];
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
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 3>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 2,
    coordinate_grad_ref + 2 * NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    saint_venant_kirchhoff_d3_tensor_product_hessian_diag_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, lmbda, mu, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_diag_i_msoa_in_order(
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
        void *const RSTR values,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.u[2] = (const double *)uz;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_hessian_diag_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::saint_venant_kirchhoff_proteus_hex64_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<64>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 64; ++k) kernel.place[k] = order[k];
        kernel.lmbda = lmbda;
        kernel.mu = mu;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.u[2] = (const float *)uz;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("saint_venant_kirchhoff_proteus_hex64_hessian_diag_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_diag_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_diag_i_msoa(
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
        void *const RSTR values,
        void *const stream
) {
  return cu_saint_venant_kirchhoff_proteus_hex64_hessian_diag_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, lmbda, mu, u_stride, ux, uy, uz, values, nullptr, stream);
}

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_bsr_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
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
            return sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, double, double, geom_t, 5, 4>(
                nelements, elements, points, {{(double)lmbda, (double)mu}}, {{nullptr}}, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, stream);
        }
        case (int)sizeof(float): {
            return sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, double, float, geom_t, 5, 4>(
                nelements, elements, points, {{(double)lmbda, (double)mu}}, {{nullptr}}, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, stream);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<float>, sfem::codegen::quad_line_q5<float>, float, float, geom_t, 5, 4>(
                nelements, elements, points, {{(float)lmbda, (float)mu}}, {{nullptr}}, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, stream);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_bsr_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_bsr_psd_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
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
            return sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, double, double, geom_t, 5, 4, true>(
                nelements, elements, points, {{(double)lmbda, (double)mu}}, {{nullptr}}, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (double *)values, stream);
        }
        case (int)sizeof(float): {
            return sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, double, float, geom_t, 5, 4, true>(
                nelements, elements, points, {{(double)lmbda, (double)mu}}, {{nullptr}}, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, rowptr, colidx, (float *)values, stream);
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            return sfem::tensor_product::cuda::bsr_hessian<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<float>, sfem::codegen::quad_line_q5<float>, float, float, geom_t, 5, 4, true>(
                nelements, elements, points, {{(float)lmbda, (float)mu}}, {{nullptr}}, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, rowptr, colidx, (float *)values, stream);
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_bsr_psd_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_i_msoa(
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
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::tensor_product::cuda::block_diag_sym<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, double, geom_t, 5, 4>(
            nelements, elements, points, {{(double)lmbda, (double)mu}}, {{nullptr}}, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, (double *)values, stream);
    }
    case (int)sizeof(float): {
        return sfem::tensor_product::cuda::block_diag_sym<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<float>, sfem::codegen::quad_line_q5<float>, float, geom_t, 5, 4>(
            nelements, elements, points, {{(float)lmbda, (float)mu}}, {{nullptr}}, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, (float *)values, stream);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_psd_i_msoa(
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
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        return sfem::tensor_product::cuda::block_diag_sym<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<double>, sfem::codegen::quad_line_q5<double>, double, geom_t, 5, 4, true>(
            nelements, elements, points, {{(double)lmbda, (double)mu}}, {{nullptr}}, u_stride, (const double *)ux, (const double *)uy, (const double *)uz, (double *)values, stream);
    }
    case (int)sizeof(float): {
        return sfem::tensor_product::cuda::block_diag_sym<sfem::codegen::saint_venant_kirchhoff_d3_tensor_product_point_tangent, sfem::codegen::ref_line_p3_q5<float>, sfem::codegen::quad_line_q5<float>, float, geom_t, 5, 4, true>(
            nelements, elements, points, {{(float)lmbda, (float)mu}}, {{nullptr}}, u_stride, (const float *)ux, (const float *)uy, (const float *)uz, (float *)values, stream);
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("saint_venant_kirchhoff_proteus_hex64_hessian_block_diag_sym_psd_i_msoa", -1, (int)scalar_bytes);
}
