#include <type_traits>
#include <cuda_runtime.h>
#include "continued_mooney_rivlin_prony_d2_tensor_product_local.cuh"
#include "continued_mooney_rivlin_prony_d2_tensor_product_hessian.cuh"
#include "line_p1_q2.cuh"
#include "quad_line_q2.cuh"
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

static const KernelDiagnostics continued_mooney_rivlin_prony_proteus_quad4_objective_soa_diagnostics_data = {
  "continued_mooney_rivlin_prony_proteus_quad4_objective_soa",
  "PROTEUS_QUAD4",
  2,
  4,
  4,
  16,
  2,
  5,
  8,
  2,
  6,
  8,
  0,
  12,
  12,
  1,
  1,
  {424, 568, 28, 0, 16, 0, 0, 0},
  {424, 568, 28, 0, 16, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_continued_mooney_rivlin_prony_proteus_quad4_objective_soa_diagnostics(void) {
  return &sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct continued_mooney_rivlin_prony_proteus_quad4_objective_steps_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  static constexpr int NI = ALONG ? 6 : 4;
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
  s_t C01;
  s_t C10;
  s_t Jc;
  s_t Jmin;
  s_t K;
  s_t iso_relaxation_gamma;
  const s_t *iso_history;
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
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[2 + d] = u[d][node * u_stride];
    if constexpr (ALONG) {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[(ALONG ? 4 : 2) + d] = h[d][node * h_stride];
    }
  }

  template <int S>
  __device__ __forceinline__ void energies(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const to) const {
    const s_t at_the_state[2] = {s_t(0), s_t(0)};
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    const s_t *bh_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bh_streams[shape * 2 + d] = &in[shape][(ALONG ? 4 : 2) + d];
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
    s_t bdet0[NQ];
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    continued_mooney_rivlin_prony_d2_tensor_product_objective_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
          kernel.C01 = C01;
          kernel.C10 = C10;
          kernel.Jc = Jc;
          kernel.Jmin = Jmin;
          kernel.K = K;
          kernel.iso_relaxation_gamma = iso_relaxation_gamma;
          kernel.iso_history = (const double *)iso_history;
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
          return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa");
        }
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const double *)iso_history;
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
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
          kernel.C01 = C01;
          kernel.C10 = C10;
          kernel.Jc = Jc;
          kernel.Jmin = Jmin;
          kernel.K = K;
          kernel.iso_relaxation_gamma = iso_relaxation_gamma;
          kernel.iso_history = (const float *)iso_history;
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
          return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa");
        }
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const float *)iso_history;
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
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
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
  return cu_continued_mooney_rivlin_prony_proteus_quad4_objective_steps_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, h_stride, hx, hy, nsteps, steps, value, sums, nullptr, stream);
}

namespace sfem {
namespace codegen {

static const KernelDiagnostics continued_mooney_rivlin_prony_proteus_quad4_gradient_soa_diagnostics_data = {
  "continued_mooney_rivlin_prony_proteus_quad4_gradient_soa",
  "PROTEUS_QUAD4",
  2,
  4,
  4,
  16,
  2,
  5,
  8,
  2,
  6,
  8,
  0,
  12,
  12,
  8,
  8,
  {584, 876, 68, 0, 32, 0, 0, 0},
  {584, 876, 68, 0, 32, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_continued_mooney_rivlin_prony_proteus_quad4_gradient_soa_diagnostics(void) {
  return &sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct continued_mooney_rivlin_prony_proteus_quad4_gradient_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  static constexpr int NI = 4;
  static constexpr int NO = 2;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t C01;
  s_t C10;
  s_t Jc;
  s_t Jmin;
  s_t K;
  s_t iso_relaxation_gamma;
  const s_t *iso_history;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[2 + d] = u[d][node * u_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bout_streams[shape * 2 + d] = &out[shape][d];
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
    s_t bdet0[NQ];
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    continued_mooney_rivlin_prony_d2_tensor_product_gradient_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_gradient_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const double *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_gradient_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const float *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_gradient_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_gradient_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_gradient_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const stream
) {
  return cu_continued_mooney_rivlin_prony_proteus_quad4_gradient_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, out_stride, outx, outy, nullptr, stream);
}

namespace sfem {
namespace codegen {

static const KernelDiagnostics continued_mooney_rivlin_prony_proteus_quad4_apply_soa_diagnostics_data = {
  "continued_mooney_rivlin_prony_proteus_quad4_apply_soa",
  "PROTEUS_QUAD4",
  2,
  4,
  4,
  16,
  2,
  5,
  8,
  2,
  6,
  8,
  8,
  12,
  12,
  8,
  8,
  {1008, 1564, 108, 0, 48, 0, 0, 0},
  {1008, 1564, 108, 0, 48, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_continued_mooney_rivlin_prony_proteus_quad4_apply_soa_diagnostics(void) {
  return &sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct continued_mooney_rivlin_prony_proteus_quad4_apply_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  static constexpr int NI = 6;
  static constexpr int NO = 2;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t C01;
  s_t C10;
  s_t Jc;
  s_t Jmin;
  s_t K;
  s_t iso_relaxation_gamma;
  const s_t *iso_history;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[2 + d] = u[d][node * u_stride];
#pragma unroll
    for (int d = 0; d < NC; ++d) in[4 + d] = h[d][node * h_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    const s_t *bh_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bh_streams[shape * 2 + d] = &in[shape][4 + d];
    }
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bout_streams[shape * 2 + d] = &out[shape][d];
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
    s_t bdet0[NQ];
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    continued_mooney_rivlin_prony_d2_tensor_product_apply_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_apply_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const double *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.h[1] = (const double *)hy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_apply_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const float *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.h[1] = (const float *)hy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_apply_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_apply_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_apply_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const void *const RSTR hy,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const RSTR outy,
        void *const stream
) {
  return cu_continued_mooney_rivlin_prony_proteus_quad4_apply_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, h_stride, hx, hy, out_stride, outx, outy, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  static constexpr int NI = 4;
  static constexpr int NO = 2;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 0;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = false;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t C01;
  s_t C10;
  s_t Jc;
  s_t Jmin;
  s_t K;
  s_t iso_relaxation_gamma;
  const s_t *iso_history;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[2 + d] = u[d][node * u_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bout_streams[shape * 2 + d] = &out[shape][d];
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
    s_t bdet0[NQ];
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    continued_mooney_rivlin_prony_d2_tensor_product_hessian_diag_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const double *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.out_stride = 2;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const float *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.out_stride = 2;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        void *const stream
) {
  return cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_diag_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, values, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  static constexpr int NI = 4;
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
  s_t C01;
  s_t C10;
  s_t Jc;
  s_t Jmin;
  s_t K;
  s_t iso_relaxation_gamma;
  const s_t *iso_history;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[2 + d] = u[d][node * u_stride];
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
    const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
    const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    s_t *bout_streams[12];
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
    s_t bdet0[NQ];
    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
    coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
    isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
    coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
    coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);
    continued_mooney_rivlin_prony_d2_tensor_product_hessian_block_diag_sym_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history + evb, nelements, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const double *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.out_stride = 3;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        kernel.out_components[2] = (double *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_macro_i_msoa_kernel<sfem::codegen::OneElement<4>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 4; ++k) kernel.place[k] = order[k];
        kernel.C01 = C01;
        kernel.C10 = C10;
        kernel.Jc = Jc;
        kernel.Jmin = Jmin;
        kernel.K = K;
        kernel.iso_relaxation_gamma = iso_relaxation_gamma;
        kernel.iso_history = (const float *)iso_history;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.out_stride = 3;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        kernel.out_components[2] = (float *)values + 2;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        void *const stream
) {
  return cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history, u_stride, ux, uy, values, nullptr, stream);
}

namespace sfem {
namespace codegen {

__host__ __device__ __forceinline__ void continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_find_cols(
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
__host__ __device__ __forceinline__ void continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  static constexpr int NC = 2;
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
    continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_find_cols(ev, cols, lenrow, ks);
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
__host__ __device__ __forceinline__ void continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_scatter_block_diag_sym(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    s_t *const RSTR values) {
  static constexpr int NC = 2;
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
__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl(
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t C01,
    const s_t C10,
    const s_t Jc,
    const s_t Jmin,
    const s_t K,
    const s_t iso_relaxation_gamma,
    const s_t *const RSTR iso_history,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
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
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  static constexpr int NDOFS = NC * NS;
  const s_t *const u_components[NC] = {ux, uy};
  const g_t *const RSTR x = points[0];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();

  static_assert(FORMAT == 1 || FORMAT == 6,
                "this kernel has no scatter for the requested matrix format");
  for (ptrdiff_t element = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; element < nelements; element += (ptrdiff_t)blockDim.x * gridDim.x) {
    idx_t ev[NS];
    s_t element_matrix[NDOFS * NDOFS];
    s_t bcoordinate_data[NS * ND];
    s_t bu_data[NS * NC];
    s_t badj0[NQ];
    s_t badj1[NQ];
    s_t badj2[NQ];
    s_t badj3[NQ];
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
        bcoordinate_data[shape * ND + d] = s_t(points[d][node]);
        bu_data[shape * NC + d] = u_components[d][node * u_stride];
      }
    }

    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
        coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

    continued_mooney_rivlin_prony_d2_tensor_product_direct_hessian_tensor_product_element_matrix<s_t, NQ, NS, PROJECT>(badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, iso_history + element, nelements, bu_data, element_matrix);

    if constexpr (FORMAT == 1) {
      continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_scatter_bsr(ev, element_matrix, rowptr, colidx, values);
    } else if constexpr (FORMAT == 6) {
      continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_scatter_block_diag_sym(ev, element_matrix, values);
    }
  }

}

} // namespace codegen
} // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_bsr_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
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
            sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<double, double, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<double, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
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
            sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<float, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("continued_mooney_rivlin_prony_proteus_quad4_hessian_bsr_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_bsr_psd_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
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
            sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<double, double, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<double, float, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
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
            sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<float, float, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("continued_mooney_rivlin_prony_proteus_quad4_hessian_bsr_psd_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_psd_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        const real_t K,
        const real_t iso_relaxation_gamma,
        const void *const RSTR iso_history,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        void *const stream
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = 256;
        const int grid_size = (int)((nelements + block_size - 1) / block_size);
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<double, double, geom_t, 6, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const double *)iso_history, u_stride, (const double *)ux, (const double *)uy, nullptr, nullptr, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
    }
    case (int)sizeof(float): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = 256;
        const int grid_size = (int)((nelements + block_size - 1) / block_size);
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl<float, float, geom_t, 6, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, K, iso_relaxation_gamma, (const float *)iso_history, u_stride, (const float *)ux, (const float *)uy, nullptr, nullptr, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_hessian_i_msoa_assemble_impl");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_hessian_block_diag_sym_psd_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_soa_diagnostics_data = {
  "continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_soa",
  "PROTEUS_QUAD4",
  2,
  4,
  4,
  16,
  2,
  5,
  8,
  2,
  4,
  8,
  0,
  12,
  12,
  0,
  0,
  {448, 724, 72, 0, 32, 0, 0, 0},
  {448, 724, 72, 0, 32, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_soa_diagnostics(void) {
  return &sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_soa_diagnostics_data;
}


namespace sfem {
namespace codegen {

template <typename s_t, typename g_t>
__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa_impl(
        const ptrdiff_t nelements,
        const ptrdiff_t,
        idx_t **const RSTR elements,
        const g_t *const *const RSTR points,
        const s_t C01,
        const s_t C10,
        const s_t Jc,
        const s_t Jmin,
        s_t *const RSTR iso_stress,
        const ptrdiff_t u_stride,
        const s_t *const RSTR ux,
        const s_t *const RSTR uy
) {
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 4;
  static constexpr int NS = 4;
  const g_t *const RSTR x = points[0];
  const g_t *const RSTR y = points[1];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();

  for (ptrdiff_t evb = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; evb < nelements; evb += (ptrdiff_t)blockDim.x * gridDim.x) {
    idx_t ev[NS];
    s_t bu_data[NS * NC];
    s_t bcoordinate_data[NS * ND];
    s_t badj0[NQ];
    s_t badj1[NQ];
    s_t badj2[NQ];
    s_t badj3[NQ];
    s_t bdet0[NQ];

    for (int element_node = 0; element_node < NS; ++element_node) {
      const idx_t *const RSTR element_shape = elements[element_node] + evb;
      idx_t *const RSTR ev_node = &ev[element_node];
      {
        ev_node[0] = element_shape[0];
      }
    }
    const g_t *const coordinate_components[ND] = {x, y};

    for (int shape = 0; shape < NS; ++shape) {
      const idx_t *const RSTR ev_shape = &ev[shape];
      for (int d = 0; d < ND; ++d) {
        {
          bcoordinate_data[shape * ND + d] = coordinate_components[d][ev_shape[0]];
        }
      }
    }
    const s_t *const u_components[NC] = {ux, uy};

    for (int shape = 0; shape < NS; ++shape) {
      const idx_t *const RSTR ev_shape = &ev[shape];
      for (int d = 0; d < NC; ++d) {
        {
          const idx_t node = ev_shape[0];
          bu_data[shape * NC + d] = u_components[d][node * u_stride];
        }
      }
    }

    const s_t *bu_streams[NS * NC];
    for (int stream = 0; stream < NS * NC; ++stream) {
      bu_streams[stream] = &bu_data[stream];
    }

    s_t coordinate_grad_ref[ND * NQ * ND];
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 0,
        coordinate_grad_ref + 0);
    tensor_gradient_contiguous_scalar<s_t, NQ, NS, 2>(
        isoparametric_shape_1d, isoparametric_grad_1d, bcoordinate_data, 1,
        coordinate_grad_ref + NQ * ND);

    s_t *coordinate_grad_ref_adjugate_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    geometry_jacobian_adjugate_and_determinant_scalar<s_t, ND, NQ>(
        coordinate_grad_ref, coordinate_grad_ref_adjugate_streams, bdet0);

    continued_mooney_rivlin_prony_d2_tensor_product_quadrature_output_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, C01, C10, Jc, Jmin, iso_stress + evb, nelements, bu_streams);

  }

}

} // namespace codegen
} // namespace sfem

extern "C" int cu_continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t C01,
        const real_t C10,
        const real_t Jc,
        const real_t Jmin,
        void *const RSTR iso_stress,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const stream
) {
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = 256;
        const int grid_size = (int)((nelements + block_size - 1) / block_size);
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa_impl<double, geom_t><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, (double *)iso_stress, u_stride, (const double *)ux, (const double *)uy);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa_impl");
    }
    case (int)sizeof(float): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = 256;
        const int grid_size = (int)((nelements + block_size - 1) / block_size);
        sfem::codegen::continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa_impl<float, geom_t><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, C01, C10, Jc, Jmin, (float *)iso_stress, u_stride, (const float *)ux, (const float *)uy);
        return sfem::codegen::launch_status("continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa_impl");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("continued_mooney_rivlin_prony_proteus_quad4_quadrature_output_i_msoa", -1, (int)scalar_bytes);
}
