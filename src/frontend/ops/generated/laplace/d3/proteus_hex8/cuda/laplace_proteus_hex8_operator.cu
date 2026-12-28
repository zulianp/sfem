#include <type_traits>
#include <cuda_runtime.h>
#include "laplace_d3_tensor_product_local.cuh"
#include "laplace_d3_tensor_product_hessian.cuh"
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

static const KernelDiagnostics laplace_proteus_hex8_objective_soa_diagnostics_data = {
  "laplace_proteus_hex8_objective_soa",
  "PROTEUS_HEX8",
  3,
  8,
  8,
  16,
  2,
  10,
  8,
  2,
  1,
  8,
  0,
  0,
  0,
  1,
  1,
  {99, 94, 0, 0, 0, 0, 0, 0},
  {696, 864, 8, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_laplace_proteus_hex8_objective_soa_diagnostics(void) {
  return &sfem::codegen::laplace_proteus_hex8_objective_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int NS = 8;
  static constexpr int NI = ALONG ? 2 : 1;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 3 : 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = ALONG ? 3 : 4;
  static constexpr int NW = 0;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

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
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bu_streams[shape * 1 + d] = &in[shape][0 + d];
    }
    const s_t *bh_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bh_streams[shape * 1 + d] = &in[shape][(ALONG ? 1 : 0) + d];
    }
    laplace_d3_tensor_product_hex8_affine_objective_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bu_streams, bh_streams, ALONG ? 2 : 1, at_the_state, (ptrdiff_t)1, to);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_objective_steps_macro_a_msoa(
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
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, double, false> kernel{};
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_a_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, float, false> kernel{};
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_a_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_objective_steps_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_objective_steps_a_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_met0;
          kernel.geometries[1] = g_met1;
          kernel.geometries[2] = g_met2;
          kernel.geometries[3] = g_met3;
          kernel.geometries[4] = g_met4;
          kernel.geometries[5] = g_met5;
          for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_a_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_a_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.geometries[0] = g_met0;
          kernel.geometries[1] = g_met1;
          kernel.geometries[2] = g_met2;
          kernel.geometries[3] = g_met3;
          kernel.geometries[4] = g_met4;
          kernel.geometries[5] = g_met5;
          for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_a_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_objective_steps_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_objective_steps_a_msoa(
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
  return cu_laplace_proteus_hex8_objective_steps_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, ux, h_stride, hx, nsteps, steps, value, sums, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t, bool ALONG = true>
struct laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  static constexpr int NQ = 8;
  static constexpr int NS = 8;
  static constexpr int NI = ALONG ? 5 : 4;
  static constexpr int NO = 0;
  static constexpr int NE = ALONG ? 0 : 1;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = ALONG ? 2 : 2;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = true;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
#pragma unroll
    for (int d = 0; d < NC; ++d) in[3 + d] = u[d][node * u_stride];
    if constexpr (ALONG) {
#pragma unroll
    for (int d = 0; d < NC; ++d) in[(ALONG ? 4 : 3) + d] = h[d][node * h_stride];
    }
  }

  template <int S>
  __device__ __forceinline__ void energies(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const to) const {
    const s_t at_the_state[2] = {s_t(0), s_t(0)};
    s_t u_modes[NS * 1];
    trilinear_modes<s_t, NS, 1>(in, 3, u_modes);
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bu_streams[shape * 1 + d] = &u_modes[shape * NC + d];
    }
    s_t h_modes[NS * 1];
    trilinear_modes<s_t, NS, 1>(in, (ALONG ? 4 : 3), h_modes);
    const s_t *bh_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bh_streams[shape * 1 + d] = &h_modes[shape * NC + d];
    }
    s_t bcoordinate_data[NS * 3];
    trilinear_modes<s_t, NS, 3>(in, 0, bcoordinate_data);
    for (int q = 0; q < NQ; ++q) {
      static constexpr int NQ = 1;  // of the block
      const TrilinearPoint<s_t> at_q(q);
      const TrilinearPoint<s_t> *const isoparametric_shape_1d = &at_q;
      const TrilinearPoint<s_t> *const isoparametric_grad_1d = &at_q;
      const s_t *const isoparametric_q_weight_1d = &at_q.weight;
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
      laplace_d3_tensor_product_objective_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, kappa, bu_streams, bh_streams, ALONG ? nsteps : 1, ALONG ? steps : at_the_state, ALONG ? (ptrdiff_t)blockDim.x : (ptrdiff_t)1, to);
    }
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_objective_steps_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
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
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = macro_elements;
          kernel.points = points;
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_i_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_i_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = macro_elements;
          kernel.points = points;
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_i_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_macro_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_objective_steps_macro_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_objective_steps_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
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
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, double, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_i_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_i_msoa");
    }
    case (int)sizeof(float): {
        if (!steps) {  // the state alone
          sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, float, false> kernel{};
          kernel.nelements = nelements;
          kernel.elements = elements;
          kernel.points = points;
          for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
          return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_i_msoa");
        }
        sfem::codegen::laplace_proteus_hex8_objective_steps_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_objective_steps_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_objective_steps_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_objective_steps_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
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
  return cu_laplace_proteus_hex8_objective_steps_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, u_stride, ux, h_stride, hx, nsteps, steps, value, sums, nullptr, stream);
}

namespace sfem {
namespace codegen {

static const KernelDiagnostics laplace_proteus_hex8_gradient_soa_diagnostics_data = {
  "laplace_proteus_hex8_gradient_soa",
  "PROTEUS_HEX8",
  3,
  8,
  8,
  16,
  2,
  10,
  8,
  2,
  1,
  8,
  0,
  0,
  0,
  8,
  8,
  {69, 33, 0, 0, 0, 0, 0, 0},
  {680, 816, 8, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_laplace_proteus_hex8_gradient_soa_diagnostics(void) {
  return &sfem::codegen::laplace_proteus_hex8_gradient_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_proteus_hex8_gradient_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int NS = 8;
  static constexpr int NI = 1;
  static constexpr int NO = 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 0;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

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
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bu_streams[shape * 1 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out[shape][d];
    }
    laplace_d3_tensor_product_hex8_affine_gradient_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bu_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_gradient_macro_a_msoa(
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
        sfem::codegen::laplace_proteus_hex8_gradient_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_gradient_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_gradient_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_gradient_a_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_gradient_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_gradient_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_gradient_a_msoa(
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
  return cu_laplace_proteus_hex8_gradient_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, ux, out_stride, outx, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_proteus_hex8_gradient_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  static constexpr int NQ = 8;
  static constexpr int NS = 8;
  static constexpr int NI = 4;
  static constexpr int NO = 1;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 2;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = true;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t kappa;
  ptrdiff_t u_stride;
  const s_t *u[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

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
    s_t u_modes[NS * 1];
    trilinear_modes<s_t, NS, 1>(in, 3, u_modes);
    const s_t *bu_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bu_streams[shape * 1 + d] = &u_modes[shape * NC + d];
    }
    s_t bcoordinate_data[NS * 3];
    trilinear_modes<s_t, NS, 3>(in, 0, bcoordinate_data);
    s_t out_modes[NS * 1] = {};
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out_modes[shape * NO + d];
    }
    for (int q = 0; q < NQ; ++q) {
      static constexpr int NQ = 1;  // of the block
      const TrilinearPoint<s_t> at_q(q);
      const TrilinearPoint<s_t> *const isoparametric_shape_1d = &at_q;
      const TrilinearPoint<s_t> *const isoparametric_grad_1d = &at_q;
      const s_t *const isoparametric_q_weight_1d = &at_q.weight;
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
      laplace_d3_tensor_product_gradient_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, kappa, bu_streams, bout_streams);
    }
    add_trilinear_modes<s_t, NS, 1>(s_t(0.25), out_modes, out);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_gradient_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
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
        sfem::codegen::laplace_proteus_hex8_gradient_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_macro_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_gradient_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_macro_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_gradient_macro_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_gradient_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const double *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_gradient_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.u_stride = u_stride;
        kernel.u[0] = (const float *)ux;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_gradient_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_gradient_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_gradient_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        const ptrdiff_t u_stride,
        const void *const RSTR ux,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const stream
) {
  return cu_laplace_proteus_hex8_gradient_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, u_stride, ux, out_stride, outx, nullptr, stream);
}

namespace sfem {
namespace codegen {

static const KernelDiagnostics laplace_proteus_hex8_apply_soa_diagnostics_data = {
  "laplace_proteus_hex8_apply_soa",
  "PROTEUS_HEX8",
  3,
  8,
  8,
  16,
  2,
  10,
  8,
  2,
  1,
  0,
  8,
  0,
  0,
  8,
  8,
  {69, 33, 0, 0, 0, 0, 0, 0},
  {680, 816, 8, 0, 0, 0, 0, 0}
};

} // namespace codegen
} // namespace sfem

extern "C" const sfem::codegen::KernelDiagnostics *cu_laplace_proteus_hex8_apply_soa_diagnostics(void) {
  return &sfem::codegen::laplace_proteus_hex8_apply_soa_diagnostics_data;
}



namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_proteus_hex8_apply_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int NS = 8;
  static constexpr int NI = 1;
  static constexpr int NO = 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = 3;
  static constexpr int NW = 0;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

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
    const s_t *bh_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bh_streams[shape * 1 + d] = &in[shape][0 + d];
    }
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out[shape][d];
    }
    laplace_d3_tensor_product_hex8_affine_apply_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bh_streams, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_apply_macro_a_msoa(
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
        sfem::codegen::laplace_proteus_hex8_apply_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_apply_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_apply_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_apply_a_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_apply_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_apply_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_apply_a_msoa(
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
  return cu_laplace_proteus_hex8_apply_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, hx, out_stride, outx, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_proteus_hex8_apply_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  static constexpr int NQ = 8;
  static constexpr int NS = 8;
  static constexpr int NI = 4;
  static constexpr int NO = 1;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 2;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = true;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t kappa;
  ptrdiff_t h_stride;
  const s_t *h[NC];
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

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
    s_t h_modes[NS * 1];
    trilinear_modes<s_t, NS, 1>(in, 3, h_modes);
    const s_t *bh_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bh_streams[shape * 1 + d] = &h_modes[shape * NC + d];
    }
    s_t bcoordinate_data[NS * 3];
    trilinear_modes<s_t, NS, 3>(in, 0, bcoordinate_data);
    s_t out_modes[NS * 1] = {};
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out_modes[shape * NO + d];
    }
    for (int q = 0; q < NQ; ++q) {
      static constexpr int NQ = 1;  // of the block
      const TrilinearPoint<s_t> at_q(q);
      const TrilinearPoint<s_t> *const isoparametric_shape_1d = &at_q;
      const TrilinearPoint<s_t> *const isoparametric_grad_1d = &at_q;
      const s_t *const isoparametric_q_weight_1d = &at_q.weight;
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
      laplace_d3_tensor_product_apply_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, kappa, bh_streams, bout_streams);
    }
    add_trilinear_modes<s_t, NS, 1>(s_t(0.25), out_modes, out);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_apply_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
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
        sfem::codegen::laplace_proteus_hex8_apply_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_macro_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_apply_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_macro_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_apply_macro_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_apply_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const double *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_apply_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.h_stride = h_stride;
        kernel.h[0] = (const float *)hx;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)outx;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_apply_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_apply_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_apply_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        const ptrdiff_t h_stride,
        const void *const RSTR hx,
        const ptrdiff_t out_stride,
        void *const RSTR outx,
        void *const stream
) {
  return cu_laplace_proteus_hex8_apply_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, h_stride, hx, out_stride, outx, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int NS = 8;
  static constexpr int NI = 0;
  static constexpr int NO = 1;
  static constexpr int NG = 6;
  static constexpr int SINGLE_LEVEL = 4;
  static constexpr int NW = 0;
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
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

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
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out[shape][d];
    }
    laplace_d3_tensor_product_hex8_affine_hessian_block_diag_sym_block<s_t, NS>(bgeom_metric0, bgeom_metric1, bgeom_metric2, bgeom_metric3, bgeom_metric4, bgeom_metric5, kappa, bout_streams);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa(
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
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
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
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_hessian_block_diag_sym_a_msoa_in_order(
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
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.out_stride = 1;
        kernel.out_components[0] = (double *)values + 0;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_a_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.geometries[0] = g_met0;
        kernel.geometries[1] = g_met1;
        kernel.geometries[2] = g_met2;
        kernel.geometries[3] = g_met3;
        kernel.geometries[4] = g_met4;
        kernel.geometries[5] = g_met5;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.out_stride = 1;
        kernel.out_components[0] = (float *)values + 0;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_a_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_hessian_block_diag_sym_a_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_hessian_block_diag_sym_a_msoa(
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
  return cu_laplace_proteus_hex8_hessian_block_diag_sym_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, values, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename Lattice, typename s_t>
struct laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa_kernel {
  using scalar = s_t;
  using lattice = Lattice;
  static constexpr int ND = 3;
  static constexpr int NQ = 8;
  static constexpr int NS = 8;
  static constexpr int NI = 3;
  static constexpr int NO = 1;
  static constexpr int NG = 0;
  static constexpr int SINGLE_LEVEL = 2;
  static constexpr int NW = 0;
  static constexpr bool UNIFORM = false;
  static constexpr bool BY_CELLS = true;
  static constexpr bool FIXED_LEVELS = false;

  ptrdiff_t nelements;
  idx_t *const *elements;
  const geom_t *const *points;
  s_t kappa;
  ptrdiff_t out_stride;
  s_t *out_components[NO];

  // The place of a micro element's node k in the connectivity of a mesh of elements.
  int place[NS] = {0, 1, 2, 3, 4, 5, 6, 7};

  __device__ __forceinline__ void geometry(const ptrdiff_t e, s_t (&g)[NG + 1]) const {
  }

  __device__ __forceinline__ void read(const idx_t node, s_t (&in)[NI + 1]) const {
#pragma unroll
    for (int d = 0; d < ND; ++d) in[d] = s_t(points[d][node]);
  }

  template <int S>
  __device__ __forceinline__ void element(const std::integral_constant<int, S> shape_of, const ptrdiff_t evb, const s_t (&g)[NG + 1], const s_t *const (&in)[NS], s_t *const (&out)[NS]) const {
    s_t bcoordinate_data[NS * 3];
    trilinear_modes<s_t, NS, 3>(in, 0, bcoordinate_data);
    s_t out_modes[NS * 1] = {};
    s_t *bout_streams[8];
#pragma unroll
    for (int shape = 0; shape < NS; ++shape) {
#pragma unroll
      for (int d = 0; d < 1; ++d) bout_streams[shape * 1 + d] = &out_modes[shape * NO + d];
    }
    for (int q = 0; q < NQ; ++q) {
      static constexpr int NQ = 1;  // of the block
      const TrilinearPoint<s_t> at_q(q);
      const TrilinearPoint<s_t> *const isoparametric_shape_1d = &at_q;
      const TrilinearPoint<s_t> *const isoparametric_grad_1d = &at_q;
      const s_t *const isoparametric_q_weight_1d = &at_q.weight;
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
      laplace_d3_tensor_product_hessian_block_diag_sym_block<s_t, NQ, NS>(1, badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, kappa, bout_streams);
    }
    add_trilinear_modes<s_t, NS, 1>(s_t(1), out_modes, out);
  }

  __device__ __forceinline__ void add(const idx_t node, const int c, const s_t x) const {
    s_t *const to = out_components[c] + node * out_stride;
    atomicAdd(to, x);
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa(
    const int scalar_bytes,
    const int level,
    const ptrdiff_t nelements,
    const ptrdiff_t nnodes,
    idx_t **const RSTR macro_elements,
    const geom_t *const *const RSTR points,
    const real_t kappa,
    const ptrdiff_t out_stride,
    void *const RSTR out0,
    void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
        kernel.kappa = kappa;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (double *)out0;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa_kernel<sfem::codegen::MacroHexahedron, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = macro_elements;
        kernel.points = points;
        kernel.kappa = kappa;
        kernel.out_stride = out_stride;
        kernel.out_components[0] = (float *)out0;
        sfem::codegen::walk(kernel, nelements, level, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa", -1, (int)scalar_bytes);
}

extern "C" int cu_laplace_proteus_hex8_hessian_block_diag_sym_i_msoa_in_order(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        void *const RSTR values,
        const int *const RSTR order,
        void *const stream
) {
  (void)nnodes;
  switch (scalar_bytes) {
    case (int)sizeof(double): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, double> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.out_stride = 1;
        kernel.out_components[0] = (double *)values + 0;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_i_msoa");
    }
    case (int)sizeof(float): {
        sfem::codegen::laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa_kernel<sfem::codegen::OneElement<8>, float> kernel{};
        kernel.nelements = nelements;
        kernel.elements = elements;
        kernel.points = points;
        for (int k = 0; order && k < 8; ++k) kernel.place[k] = order[k];
        kernel.kappa = kappa;
        kernel.out_stride = 1;
        kernel.out_components[0] = (float *)values + 0;
        sfem::codegen::walk(kernel, nelements, 1, (cudaStream_t)stream);
        return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_block_diag_sym_i_msoa");
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_dispatch("laplace_proteus_hex8_hessian_block_diag_sym_i_msoa_in_order", -1, (int)scalar_bytes);
}


extern "C" int cu_laplace_proteus_hex8_hessian_block_diag_sym_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        void *const RSTR values,
        void *const stream
) {
  return cu_laplace_proteus_hex8_hessian_block_diag_sym_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, values, nullptr, stream);
}


namespace sfem {
namespace codegen {

template <typename s_t>
struct laplace_proteus_hex8_hessian_bsr_a_msoa_pairs {
  using scalar = s_t;
  static constexpr int NC = 1;
  static constexpr int NS = 8;
  static constexpr int NG = 6;

  idx_t *const *elements;
  const geom_t *geometries[NG];
  s_t kappa;

  // The place of node k in the connectivity.
  static __device__ __forceinline__ int place(const int k) {
    static constexpr __constant__ int at[NS] = {0, 1, 2, 3, 4, 5, 6, 7};
    return at[k];
  }

  // The integrals of d_i(phi_a) d_j(phi_b) over the reference element, by i and then j.
  static __device__ __forceinline__ const s_t *integrals(const int a, const int b) {
    static constexpr __constant__ s_t of_pair[NS * NS][9] = {
        {s_t(1) / 9, s_t(1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(1) / 9, s_t(1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(1) / 9},
        {s_t(-1) / 9, s_t(1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 18, s_t(1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 18},
        {s_t(1) / 18, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 9, s_t(1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(1) / 18},
        {s_t(-1) / 18, s_t(-1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 18, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(1) / 36},
        {s_t(1) / 18, s_t(1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 18, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(-1) / 9},
        {s_t(-1) / 18, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 36, s_t(-1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(-1) / 18},
        {s_t(1) / 36, s_t(-1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 18, s_t(-1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 18},
        {s_t(-1) / 36, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 36, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 36},
        {s_t(-1) / 9, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 18, s_t(1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(1) / 18},
        {s_t(1) / 9, s_t(-1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 9, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 9},
        {s_t(-1) / 18, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 18, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(1) / 36},
        {s_t(1) / 18, s_t(1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 9, s_t(1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(1) / 18},
        {s_t(-1) / 18, s_t(-1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(1) / 36, s_t(-1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(-1) / 18},
        {s_t(1) / 18, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 18, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(-1) / 9},
        {s_t(-1) / 36, s_t(1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 36, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 36},
        {s_t(1) / 36, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 18, s_t(-1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 18},
        {s_t(1) / 18, s_t(1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 9, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(1) / 18},
        {s_t(-1) / 18, s_t(1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 18, s_t(-1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(1) / 36},
        {s_t(1) / 9, s_t(-1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 9, s_t(-1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 9},
        {s_t(-1) / 9, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(1) / 18, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 18},
        {s_t(1) / 36, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 18, s_t(1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 18},
        {s_t(-1) / 36, s_t(1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 36, s_t(1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 36},
        {s_t(1) / 18, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 18, s_t(1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(-1) / 9},
        {s_t(-1) / 18, s_t(-1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 36, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(-1) / 18},
        {s_t(-1) / 18, s_t(-1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 18, s_t(-1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(1) / 36},
        {s_t(1) / 18, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 9, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(1) / 18},
        {s_t(-1) / 9, s_t(1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 18, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 18},
        {s_t(1) / 9, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 9, s_t(-1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 9},
        {s_t(-1) / 36, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 36, s_t(1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 36},
        {s_t(1) / 36, s_t(-1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 18, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 18},
        {s_t(-1) / 18, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 36, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(-1) / 18},
        {s_t(1) / 18, s_t(1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(1) / 18, s_t(1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(-1) / 9},
        {s_t(1) / 18, s_t(1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(1) / 18, s_t(1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(-1) / 9},
        {s_t(-1) / 18, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 36, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(-1) / 18},
        {s_t(1) / 36, s_t(-1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 18, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 18},
        {s_t(-1) / 36, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 36, s_t(1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 36},
        {s_t(1) / 9, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 9, s_t(-1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 9},
        {s_t(-1) / 9, s_t(1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 18, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 18},
        {s_t(1) / 18, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 9, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(1) / 18},
        {s_t(-1) / 18, s_t(-1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 18, s_t(-1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(1) / 36},
        {s_t(-1) / 18, s_t(-1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 36, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(-1) / 18},
        {s_t(1) / 18, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 18, s_t(1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(-1) / 9},
        {s_t(-1) / 36, s_t(1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 36, s_t(1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 36},
        {s_t(1) / 36, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 18, s_t(1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 18},
        {s_t(-1) / 9, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(1) / 18, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 18},
        {s_t(1) / 9, s_t(-1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 9, s_t(-1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 9},
        {s_t(-1) / 18, s_t(1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 18, s_t(-1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(1) / 36},
        {s_t(1) / 18, s_t(1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 9, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(1) / 18},
        {s_t(1) / 36, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 18, s_t(-1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 18},
        {s_t(-1) / 36, s_t(1) / 24, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 36, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 36},
        {s_t(1) / 18, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 18, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(-1) / 9},
        {s_t(-1) / 18, s_t(-1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(1) / 36, s_t(-1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(-1) / 18},
        {s_t(1) / 18, s_t(1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(-1) / 9, s_t(1) / 12, s_t(-1) / 24, s_t(-1) / 12, s_t(1) / 18},
        {s_t(-1) / 18, s_t(1) / 12, s_t(-1) / 24, s_t(1) / 12, s_t(-1) / 18, s_t(1) / 24, s_t(1) / 24, s_t(-1) / 24, s_t(1) / 36},
        {s_t(1) / 9, s_t(-1) / 12, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 9, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 9},
        {s_t(-1) / 9, s_t(-1) / 12, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 18, s_t(1) / 24, s_t(1) / 12, s_t(1) / 24, s_t(1) / 18},
        {s_t(-1) / 36, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 36, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(-1) / 36},
        {s_t(1) / 36, s_t(-1) / 24, s_t(-1) / 24, s_t(1) / 24, s_t(-1) / 18, s_t(-1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 18},
        {s_t(-1) / 18, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 24, s_t(1) / 36, s_t(-1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(-1) / 18},
        {s_t(1) / 18, s_t(1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 18, s_t(-1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(-1) / 9},
        {s_t(-1) / 18, s_t(-1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(-1) / 18, s_t(1) / 24, s_t(-1) / 24, s_t(-1) / 24, s_t(1) / 36},
        {s_t(1) / 18, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 12, s_t(-1) / 9, s_t(1) / 12, s_t(1) / 24, s_t(-1) / 12, s_t(1) / 18},
        {s_t(-1) / 9, s_t(1) / 12, s_t(1) / 12, s_t(-1) / 12, s_t(1) / 18, s_t(1) / 24, s_t(-1) / 12, s_t(1) / 24, s_t(1) / 18},
        {s_t(1) / 9, s_t(1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(1) / 9, s_t(1) / 12, s_t(1) / 12, s_t(1) / 12, s_t(1) / 9},
    };
    return of_pair[a * NS + b];
  }

  __device__ __forceinline__ void entry(const s_t (&g)[NG], const s_t *const of_pair, s_t (&w)[NC * NC]) const {
    const s_t metric_scale = kappa;
    const s_t of_metric = metric_scale*(g[0]*of_pair[0] + g[1]*of_pair[1] + g[1]*of_pair[3] + g[2]*of_pair[2] + g[2]*of_pair[6] + g[3]*of_pair[4] + g[4]*of_pair[5] + g[4]*of_pair[7] + g[5]*of_pair[8]);
    w[0] = of_metric;
  }
};

}  // namespace codegen
}  // namespace sfem

extern "C" int cu_laplace_proteus_hex8_hessian_bsr_macro_a_msoa(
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
            sfem::codegen::laplace_proteus_hex8_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = macro_elements;
            kernel.geometries[0] = g_mets[0];
            kernel.geometries[1] = g_mets[1];
            kernel.geometries[2] = g_mets[2];
            kernel.geometries[3] = g_mets[3];
            kernel.geometries[4] = g_mets[4];
            kernel.geometries[5] = g_mets[5];
            kernel.kappa = kappa;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroHexahedron>(kernel, nelements, level, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_bsr_macro_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::laplace_proteus_hex8_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = macro_elements;
            kernel.geometries[0] = g_mets[0];
            kernel.geometries[1] = g_mets[1];
            kernel.geometries[2] = g_mets[2];
            kernel.geometries[3] = g_mets[3];
            kernel.geometries[4] = g_mets[4];
            kernel.geometries[5] = g_mets[5];
            kernel.kappa = kappa;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroHexahedron>(kernel, nelements, level, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_bsr_macro_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::laplace_proteus_hex8_hessian_bsr_a_msoa_pairs<float> kernel{};
            kernel.elements = macro_elements;
            kernel.geometries[0] = g_mets[0];
            kernel.geometries[1] = g_mets[1];
            kernel.geometries[2] = g_mets[2];
            kernel.geometries[3] = g_mets[3];
            kernel.geometries[4] = g_mets[4];
            kernel.geometries[5] = g_mets[5];
            kernel.kappa = kappa;
            sfem::codegen::assemble_lattice<sfem::codegen::MacroHexahedron>(kernel, nelements, level, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_bsr_macro_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("laplace_proteus_hex8_hessian_bsr_macro_a_msoa", (int)scalar_bytes, (int)values_bytes);
}

extern "C" int cu_laplace_proteus_hex8_hessian_bsr_a_msoa(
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
            sfem::codegen::laplace_proteus_hex8_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_met0;
            kernel.geometries[1] = g_met1;
            kernel.geometries[2] = g_met2;
            kernel.geometries[3] = g_met3;
            kernel.geometries[4] = g_met4;
            kernel.geometries[5] = g_met5;
            kernel.kappa = kappa;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (double *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_bsr_a_msoa");
        }
        case (int)sizeof(float): {
            sfem::codegen::laplace_proteus_hex8_hessian_bsr_a_msoa_pairs<double> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_met0;
            kernel.geometries[1] = g_met1;
            kernel.geometries[2] = g_met2;
            kernel.geometries[3] = g_met3;
            kernel.geometries[4] = g_met4;
            kernel.geometries[5] = g_met5;
            kernel.kappa = kappa;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    case (int)sizeof(float): {
      switch (values_bytes) {
        case (int)sizeof(float): {
            sfem::codegen::laplace_proteus_hex8_hessian_bsr_a_msoa_pairs<float> kernel{};
            kernel.elements = elements;
            kernel.geometries[0] = g_met0;
            kernel.geometries[1] = g_met1;
            kernel.geometries[2] = g_met2;
            kernel.geometries[3] = g_met3;
            kernel.geometries[4] = g_met4;
            kernel.geometries[5] = g_met5;
            kernel.kappa = kappa;
            sfem::codegen::assemble_pairs(kernel, nelements, rowptr, colidx, (float *)values, (cudaStream_t)stream);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_bsr_a_msoa");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("laplace_proteus_hex8_hessian_bsr_a_msoa", (int)scalar_bytes, (int)values_bytes);
}


namespace sfem {
namespace codegen {

__host__ __device__ __forceinline__ void laplace_proteus_hex8_hessian_i_msoa_find_cols(
    const idx_t *const RSTR targets,
    const idx_t *const RSTR row,
    const int lenrow,
    idx_t *const RSTR ks) {
#pragma unroll(8)
  for (int d = 0; d < 8; ++d) {
    ks[d] = 0;
  }
  for (int k = 0; k < lenrow; ++k) {
#pragma unroll(8)
    for (int d = 0; d < 8; ++d) {
      ks[d] += row[k] < targets[d];
    }
  }
}

template <typename s_t, typename v_t>
__host__ __device__ __forceinline__ void laplace_proteus_hex8_hessian_i_msoa_scatter_bsr(
    const idx_t *const RSTR ev,
    const s_t *const RSTR element_matrix,
    const count_t *const RSTR rowptr,
    const idx_t *const RSTR colidx,
    v_t *const RSTR values) {
  static constexpr int NC = 1;
  static constexpr int NS = 8;
  count_t entries[NS * NS];
  idx_t ks[NS];
  bool has_row[NS];
  for (int i = 0; i < NS; ++i) {
    const idx_t dof_i = ev[i];
    const count_t row_begin = rowptr[dof_i];
    const int lenrow = (int)(rowptr[dof_i + 1] - row_begin);
    const idx_t *const RSTR cols = &colidx[row_begin];
    has_row[i] = lenrow > 0;
    laplace_proteus_hex8_hessian_i_msoa_find_cols(ev, cols, lenrow, ks);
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
__global__ void SFEM_GENERATED_LAUNCH_BOUNDS(256) laplace_proteus_hex8_hessian_i_msoa_assemble_impl(
    const ptrdiff_t nelements,
    const ptrdiff_t,
    idx_t **const RSTR elements,
    const g_t *const *const RSTR points,
    const s_t kappa,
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
  static constexpr int NC = 1;
  static constexpr int ND = 3;
  static constexpr int NQ = 8;
  static constexpr int NS = 8;
  static constexpr int NDOFS = NC * NS;
  const g_t *const RSTR x = points[0];
  const s_t *const isoparametric_shape_1d = sfem::codegen::ref_line_p1_q2<s_t>::shape_1d();
  const s_t *const isoparametric_grad_1d = sfem::codegen::ref_line_p1_q2<s_t>::grad_1d();
  const s_t *const isoparametric_q_weight_1d = sfem::codegen::quad_line_q2<s_t>::q_weight_1d();

  static_assert(FORMAT == 1,
                "this kernel has no scatter for the requested matrix format");
  for (ptrdiff_t element = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; element < nelements; element += (ptrdiff_t)blockDim.x * gridDim.x) {
    idx_t ev[NS];
    s_t element_matrix[NDOFS * NDOFS];
    s_t bcoordinate_data[NS * ND];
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
        bcoordinate_data[shape * ND + d] = s_t(points[d][node]);
      }
    }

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

    laplace_d3_tensor_product_direct_hessian_tensor_product_element_matrix<s_t, NQ, NS>(badj0, badj1, badj2, badj3, badj4, badj5, badj6, badj7, badj8, bdet0, isoparametric_shape_1d, isoparametric_grad_1d, isoparametric_q_weight_1d, kappa, element_matrix);

    if constexpr (FORMAT == 1) {
      laplace_proteus_hex8_hessian_i_msoa_scatter_bsr(ev, element_matrix, rowptr, colidx, values);
    }
  }

}

} // namespace codegen
} // namespace sfem

extern "C" int cu_laplace_proteus_hex8_hessian_bsr_i_msoa(
        const int scalar_bytes,
        const int values_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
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
            sfem::codegen::laplace_proteus_hex8_hessian_i_msoa_assemble_impl<double, double, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, kappa, rowptr, colidx, (double *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_i_msoa_assemble_impl");
        }
        case (int)sizeof(float): {
            if (nelements <= 0) return SFEM_SUCCESS;
            const int block_size = 256;
            const int grid_size = (int)((nelements + block_size - 1) / block_size);
            sfem::codegen::laplace_proteus_hex8_hessian_i_msoa_assemble_impl<double, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, kappa, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_i_msoa_assemble_impl");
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
            sfem::codegen::laplace_proteus_hex8_hessian_i_msoa_assemble_impl<float, float, geom_t, 1><<<grid_size, block_size, 0, (cudaStream_t)stream>>>(nelements, nnodes, elements, points, kappa, rowptr, colidx, (float *)values, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr);
            return sfem::codegen::launch_status("laplace_proteus_hex8_hessian_i_msoa_assemble_impl");
        }
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return sfem::codegen::unsupported_values_dispatch("laplace_proteus_hex8_hessian_bsr_i_msoa", (int)scalar_bytes, (int)values_bytes);
}
