#include <type_traits>
#include <cuda_runtime.h>
#include "modified_mooney_rivlin_d2_simplex_local.cuh"
#include "modified_mooney_rivlin_d2_simplex_hessian.cuh"
#include "quad_tri_q3.cuh"
#include "tri6_q3.cuh"
#include "quad_tri_q6.cuh"
#include "tri6_q6.cuh"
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

static const KernelDiagnostics modified_mooney_rivlin_tri6_objective_soa_diagnostics_data = {
  "modified_mooney_rivlin_tri6_objective_soa",
  "TRI6",
  2,
  6,
  6,
  16,
  4,
  5,
  72,
  6,
  3,
  12,
  0,
  0,
  0,
  1,
  1,
  {630, 768, 12, 0, 6, 0, 6, 0},
  {630, 768, 12, 0, 6, 0, 6, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_modified_mooney_rivlin_tri6_objective_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tri6_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct modified_mooney_rivlin_tri6_objective_steps_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 6;
  static constexpr int NS = 6;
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
  int place[NS] = {0, 1, 2, 3, 4, 5};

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
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_y();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tri_q6<s_t>::q_weight();
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    const s_t *bh_streams[12];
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    s_t J00_values;
    s_t J01_values;
    s_t J10_values;
    s_t J11_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      {
        J00_values += bcoordinate_data[2 * shape] * g0;
        J01_values += bcoordinate_data[2 * shape] * g1;
        J10_values += bcoordinate_data[2 * shape + 1] * g0;
        J11_values += bcoordinate_data[2 * shape + 1] * g1;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      geometry_jacobian_adjugate_and_determinant_2<s_t>(
          J00, J01, J10, J11, badj_streams, bdet0, q);
    }
    }
    modified_mooney_rivlin_d2_simplex_objective_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_q_weight, c1, c2, kappa, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tri6_objective_steps_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
          sfem::codegen::modified_mooney_rivlin_tri6_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          kernel.c1 = c1;
          kernel.c2 = c2;
          kernel.kappa = kappa;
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
          return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_objective_steps_i_msoa");
        }
        sfem::codegen::modified_mooney_rivlin_tri6_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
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
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_objective_steps_i_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::modified_mooney_rivlin_tri6_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          kernel.c1 = c1;
          kernel.c2 = c2;
          kernel.kappa = kappa;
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
          return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_objective_steps_i_msoa");
        }
        sfem::codegen::modified_mooney_rivlin_tri6_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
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
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_objective_steps_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tri6_objective_steps_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_tri6_gradient_soa_diagnostics_data = {
  "modified_mooney_rivlin_tri6_gradient_soa",
  "TRI6",
  2,
  6,
  6,
  16,
  4,
  5,
  72,
  6,
  3,
  12,
  0,
  0,
  0,
  12,
  12,
  {702, 894, 12, 0, 6, 0, 6, 0},
  {702, 894, 12, 0, 6, 0, 6, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_modified_mooney_rivlin_tri6_gradient_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tri6_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tri6_gradient_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 6;
  static constexpr int NS = 6;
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
  s_t c1;
  s_t c2;
  s_t kappa;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5};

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
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_y();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tri_q6<s_t>::q_weight();
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    s_t *bout_streams[12];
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    s_t J00_values;
    s_t J01_values;
    s_t J10_values;
    s_t J11_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      {
        J00_values += bcoordinate_data[2 * shape] * g0;
        J01_values += bcoordinate_data[2 * shape] * g1;
        J10_values += bcoordinate_data[2 * shape + 1] * g0;
        J11_values += bcoordinate_data[2 * shape + 1] * g1;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      geometry_jacobian_adjugate_and_determinant_2<s_t>(
          J00, J01, J10, J11, badj_streams, bdet0, q);
    }
    }
    modified_mooney_rivlin_d2_simplex_gradient_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_q_weight, c1, c2, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tri6_gradient_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
        sfem::codegen::modified_mooney_rivlin_tri6_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        kernel.out_components[1] = (double *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_gradient_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tri6_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        kernel.out_components[1] = (float *)outy;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_gradient_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tri6_gradient_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

static const KernelDiagnostics modified_mooney_rivlin_tri6_apply_soa_diagnostics_data = {
  "modified_mooney_rivlin_tri6_apply_soa",
  "TRI6",
  2,
  6,
  6,
  16,
  4,
  5,
  72,
  6,
  3,
  12,
  12,
  0,
  0,
  12,
  12,
  {1416, 2118, 24, 0, 6, 0, 6, 0},
  {1416, 2118, 24, 0, 6, 0, 6, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_modified_mooney_rivlin_tri6_apply_soa_diagnostics(void) {
  return &sfem::codegen::modified_mooney_rivlin_tri6_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tri6_apply_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 6;
  static constexpr int NS = 6;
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
  int place[NS] = {0, 1, 2, 3, 4, 5};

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
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_y();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tri_q6<s_t>::q_weight();
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    const s_t *bh_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bh_streams[shape * 2 + d] = &in[shape][4 + d];
    }
    s_t *bout_streams[12];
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    s_t J00_values;
    s_t J01_values;
    s_t J10_values;
    s_t J11_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      {
        J00_values += bcoordinate_data[2 * shape] * g0;
        J01_values += bcoordinate_data[2 * shape] * g1;
        J10_values += bcoordinate_data[2 * shape + 1] * g0;
        J11_values += bcoordinate_data[2 * shape + 1] * g1;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      geometry_jacobian_adjugate_and_determinant_2<s_t>(
          J00, J01, J10, J11, badj_streams, bdet0, q);
    }
    }
    modified_mooney_rivlin_d2_simplex_apply_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_q_weight, c1, c2, kappa, bu_streams, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tri6_apply_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tri6_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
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
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_apply_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tri6_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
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
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_apply_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tri6_apply_i_msoa", -1, (int)scalar_bytes);
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct modified_mooney_rivlin_tri6_hessian_diag_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 6;
  static constexpr int NS = 6;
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
  s_t c1;
  s_t c2;
  s_t kappa;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5};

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
    const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x();
    const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_y();
    const s_t *const isoparametric_q_weight = sfem::codegen::quad_tri_q6<s_t>::q_weight();
    const s_t *bu_streams[12];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 2; ++d) bu_streams[shape * 2 + d] = &in[shape][2 + d];
    }
    s_t *bout_streams[12];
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

    for (int q = 0; q < NQ; ++q) {
    s_t *badj_streams[ND * ND] = {badj0, badj1, badj2, badj3};
    s_t J00_values;
    s_t J01_values;
    s_t J10_values;
    s_t J11_values;
    {
      J00_values = s_t(0);
      J01_values = s_t(0);
      J10_values = s_t(0);
      J11_values = s_t(0);
    }
    for (int shape = 0; shape < NS; ++shape) {
      const s_t g0 = isoparametric_grad_ref_x[q * NS + shape];
      const s_t g1 = isoparametric_grad_ref_y[q * NS + shape];
      {
        J00_values += bcoordinate_data[2 * shape] * g0;
        J01_values += bcoordinate_data[2 * shape] * g1;
        J10_values += bcoordinate_data[2 * shape + 1] * g0;
        J11_values += bcoordinate_data[2 * shape + 1] * g1;
      }
    }
    {
      const s_t J00 = J00_values;
      const s_t J01 = J01_values;
      const s_t J10 = J10_values;
      const s_t J11 = J11_values;
      geometry_jacobian_adjugate_and_determinant_2<s_t>(
          J00, J01, J10, J11, badj_streams, bdet0, q);
    }
    }
    modified_mooney_rivlin_d2_simplex_hessian_diag_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, bdet0, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_q_weight, c1, c2, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tri6_hessian_diag_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::modified_mooney_rivlin_tri6_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.u[1] = (const double *)uy;
        kernel.out_stride = 2;
        kernel.out_components[0] = (double *)values + 0;
        kernel.out_components[1] = (double *)values + 1;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_diag_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::modified_mooney_rivlin_tri6_hessian_diag_macro_i_msoa_kernel<sfem::codegen::OneElement<6>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        kernel.c1 = c1;
        kernel.c2 = c2;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.u[1] = (const float *)uy;
        kernel.out_stride = 2;
        kernel.out_components[0] = (float *)values + 0;
        kernel.out_components[1] = (float *)values + 1;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_diag_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tri6_hessian_diag_i_msoa", -1, (int)scalar_bytes);
}


namespace sfem {
namespace codegen {

__host__ __device__ __forceinline__ void modified_mooney_rivlin_tri6_hessian_i_msoa_find_cols(
    const idx_t *const RSTR targets,
    const idx_t *const RSTR row,
    const int lenrow,
    idx_t *const RSTR ks) {
#pragma unroll(6)
  for (int d = 0; d < 6; ++d) {
    ks[d] = 0;
  }
  for (int k = 0; k < lenrow; ++k) {
#pragma unroll(6)
    for (int d = 0; d < 6; ++d) {
      ks[d] += row[k] < targets[d];
    }
  }
}

template <typename s_t, typename v_t>
__host__ __device__ __forceinline__ void modified_mooney_rivlin_tri6_hessian_i_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  static constexpr int NC = 2;
  static constexpr int NS = 6;
  count_t entries[NS * NS];
  idx_t ks[NS];
  bool has_row[NS];
  for (int i = 0; i < NS; ++i) {
    const idx_t dof_i = ev[i];
    const count_t row_begin = rowptr[dof_i];
    const int lenrow = (int)(rowptr[dof_i + 1] - row_begin);
    const idx_t *const RSTR cols = &colidx[row_begin];
    has_row[i] = lenrow > 0;
    modified_mooney_rivlin_tri6_hessian_i_msoa_find_cols(ev, cols, lenrow, ks);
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

template <typename s_t, typename v_t, typename g_t, int FORMAT, bool PROJECT = false>
__global__ void __launch_bounds__(sfem::cooperative::threads<6>(), sfem::cooperative::MIN_BLOCKS) modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl(
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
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
  static constexpr int NQ = 6;
  static constexpr int NS = 6;
  const s_t *const u_components[NC] = {ux, uy};
  const g_t *const RSTR x = points[0];
  const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x();
  const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_y();
  const s_t *const isoparametric_q_weight = sfem::codegen::quad_tri_q6<s_t>::q_weight();

  static_assert(FORMAT == 1,
                "this kernel has no scatter for the requested matrix format");
  static constexpr int NE = sfem::cooperative::ELEMENTS;
  __shared__ s_t T[NE][NQ][sfem::cooperative::n_packed<NC * ND>()];
  __shared__ s_t bcoordinate_data[NE][ND][NS];
  __shared__ s_t bu_data[NE][NS * NC];
  __shared__ idx_t ev[NE][NS];
  __shared__ count_t pos[NE][NS][NS];
  const s_t *const grad_ref[ND] = {isoparametric_grad_ref_x, isoparametric_grad_ref_y};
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
      for (int c = 0; c < NC; ++c) bu_data[le][shape * NC + c] = u_components[c][node * u_stride];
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
    modified_mooney_rivlin_d2_simplex_direct_hessian_reference_point_tangent<s_t, NQ, NS, PROJECT>(q, adj, det, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_q_weight, c1, c2, kappa, bu_data[le], T[le][q]);
  }
  __syncthreads();
  const int count = (int)(nelements - first < NE ? nelements - first : NE);
  sfem::cooperative::pair_blocks_bsr<s_t, v_t, NS, NQ, NC, ND>(count, T, grad_ref, pos, values);

}

} // namespace codegen
} // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tri6_hessian_bsr_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
            const int block_size = sfem::cooperative::threads<6>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl<double, double, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = sfem::cooperative::threads<6>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl<double, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl");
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
            const int block_size = sfem::cooperative::threads<6>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl<float, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("modified_mooney_rivlin_tri6_hessian_bsr_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tri6_hessian_bsr_psd_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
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
            const int block_size = sfem::cooperative::threads<6>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl<double, double, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = sfem::cooperative::threads<6>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl<double, float, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl");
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
            const int block_size = sfem::cooperative::threads<6>();
            const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
            sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl<float, float, geom_t, 1, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("modified_mooney_rivlin_tri6_hessian_bsr_psd_i_msoa", (int)scalar_bytes, (int)values_bytes);
}

namespace sfem {
namespace codegen {

template <typename s_t, typename g_t, bool PROJECT = false>
__global__ void __launch_bounds__(sfem::cooperative::threads<6>(), sfem::cooperative::MIN_BLOCKS) modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl(
    const ptrdiff_t nelements,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t c1,
    const s_t c2,
    const s_t kappa,
    const ptrdiff_t u_stride,
    const s_t *const RSTR ux,
    const s_t *const RSTR uy,
    s_t *const RSTR values) {
  static constexpr int NC = 2;
  static constexpr int ND = 2;
  static constexpr int NQ = 6;
  static constexpr int NS = 6;
  const s_t *const u_components[NC] = {ux, uy};
  const s_t *const isoparametric_grad_ref_x = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_x();
  const s_t *const isoparametric_grad_ref_y = sfem::codegen::ref_tri6_q6<s_t>::grad_ref_y();
  const s_t *const isoparametric_q_weight = sfem::codegen::quad_tri_q6<s_t>::q_weight();

  static constexpr int NE = sfem::cooperative::ELEMENTS;
  __shared__ s_t T[NE][NQ][sfem::cooperative::n_packed<NC * ND>()];
  __shared__ s_t bcoordinate_data[NE][ND][NS];
  __shared__ s_t bu_data[NE][NS * NC];
  __shared__ idx_t ev[NE][NS];
  const s_t *const grad_ref[ND] = {isoparametric_grad_ref_x, isoparametric_grad_ref_y};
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
      for (int c = 0; c < NC; ++c) bu_data[le][shape * NC + c] = u_components[c][node * u_stride];
    }
  }
  __syncthreads();
  if (active) {
    s_t adj[ND * ND];
    s_t det;
    sfem::cooperative::point_geometry<s_t, NS, ND>(bcoordinate_data[le], grad_ref, q, adj, det);
    modified_mooney_rivlin_d2_simplex_direct_hessian_reference_point_tangent<s_t, NQ, NS, PROJECT>(q, adj, det, isoparametric_grad_ref_x, isoparametric_grad_ref_y, isoparametric_q_weight, c1, c2, kappa, bu_data[le], T[le][q]);
  }
  __syncthreads();
  const int count = (int)(nelements - first < NE ? nelements - first : NE);
  sfem::cooperative::node_blocks_sym<s_t, NS, NQ, NC, ND>(count, T, grad_ref, ev, values);
}

} // namespace codegen
} // namespace sfem

extern "C" int cu_modified_mooney_rivlin_tri6_hessian_block_diag_sym_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = sfem::cooperative::threads<6>();
        const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
        sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl<double, geom_t><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (double *)values);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl");
    }
    case (int)sizeof(float): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = sfem::cooperative::threads<6>();
        const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
        sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl<float, geom_t><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (float *)values);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tri6_hessian_block_diag_sym_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_modified_mooney_rivlin_tri6_hessian_block_diag_sym_psd_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t c1,
        const real_t c2,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const void *const RSTR uy,
        void *const RSTR values,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = sfem::cooperative::threads<6>();
        const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
        sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl<double, geom_t, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, elements, points, c1, c2, kappa, u_stride, (const double *)ux, (const double *)uy, (double *)values);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl");
    }
    case (int)sizeof(float): {
        if (nelements <= 0) return SFEM_SUCCESS;
        const int block_size = sfem::cooperative::threads<6>();
        const int grid_size = (int)((nelements + sfem::cooperative::ELEMENTS - 1) / sfem::cooperative::ELEMENTS);
        sfem::codegen::modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl<float, geom_t, true><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, elements, points, c1, c2, kappa, u_stride, (const float *)ux, (const float *)uy, (float *)values);
        return sfem::codegen::launch_status("modified_mooney_rivlin_tri6_hessian_i_msoa_block_diag_sym_impl");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("modified_mooney_rivlin_tri6_hessian_block_diag_sym_psd_i_msoa", -1, (int)scalar_bytes);
}
