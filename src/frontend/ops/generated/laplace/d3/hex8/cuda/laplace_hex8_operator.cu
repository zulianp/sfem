#include "sfem_GeneratedLaplace_cuda_c_abi.hpp"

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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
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
);
extern "C" const sfem::codegen::KernelDiagnostics * cu_laplace_proteus_hex8_apply_soa_diagnostics(
        void
);
extern "C" const sfem::codegen::KernelDiagnostics * cu_laplace_proteus_hex8_gradient_soa_diagnostics(
        void
);
extern "C" const sfem::codegen::KernelDiagnostics * cu_laplace_proteus_hex8_objective_soa_diagnostics(
        void
);

#include <unordered_map>

#include "sfem_device_thread_scratch.hpp"

namespace {
  //! Reorder a device table of connectivity rows on the device.
  template <int N>
  struct ConnectivityOrder {
    int source[N];
  };

  template <typename T, int N>
  __global__ void permute_connectivity(T *const *const elements,
                                       const ConnectivityOrder<N> order,
                                       T **const permuted) {
    const int k = threadIdx.x;
    if (k < N) permuted[k] = elements[order.source[k]];
  }

  //! The permuted table's storage: one per host thread and stream, kept for the process and
  //! rewritten in stream order before each kernel that reads it. A graph's loop takes no
  //! stream-ordered allocation (HIP 6.4 captures none at all: a crash in the runtime), and
  //! captured products and gradients allocate nothing this way. The first
  //! call on a stream allocates, in relaxed capture mode: a capture under way on this thread
  //! would otherwise refuse the allocation and be invalidated.
  //! The tables of N rows, owned by device_thread_scratch.
  template <typename T, int N>
  struct PermutedConnectivityTables {
    std::unordered_map<cudaStream_t, T **> tables;
    PermutedConnectivityTables() = default;
    PermutedConnectivityTables(const PermutedConnectivityTables &) = delete;
    PermutedConnectivityTables &operator=(const PermutedConnectivityTables &) = delete;
    PermutedConnectivityTables &operator=(PermutedConnectivityTables &&other) noexcept {
      if (this != &other) {
        release();
        tables.swap(other.tables);
      }
      return *this;
    }
    ~PermutedConnectivityTables() { release(); }
    void release() {
      for (auto &entry : tables)
        if (entry.second) cudaFree(entry.second);
      tables.clear();
    }
  };

  template <typename T, int N>
  T **permuted_connectivity_table(const cudaStream_t stream) {
    T **&table = sfem::device_thread_scratch<PermutedConnectivityTables<T, N>>().tables[stream];
    if (!table) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      cudaThreadExchangeStreamCaptureMode(&mode);
      if (cudaMalloc((void **)&table, N * sizeof(T *)) != cudaSuccess) table = nullptr;
      cudaThreadExchangeStreamCaptureMode(&mode);
      sfem::device_thread_scratch_allocated<PermutedConnectivityTables<T, N>>("permuted connectivity table");
    }
    return table;
  }
}  // namespace

extern "C" int cu_laplace_hex8_apply_i_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_apply_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, h_stride, hx, out_stride, outx, order, stream);
}

extern "C" int cu_laplace_hex8_gradient_i_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_gradient_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, u_stride, ux, out_stride, outx, order, stream);
}

extern "C" int cu_laplace_hex8_hessian_block_diag_sym_i_msoa(
        const int scalar_bytes,
        const ptrdiff_t nelements,
        const ptrdiff_t nnodes,
        idx_t **const RSTR elements,
        const geom_t *const *const RSTR points,
        const real_t kappa,
        void *const RSTR values,
        void *const stream
) {
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_hessian_block_diag_sym_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, values, order, stream);
}

extern "C" int cu_laplace_hex8_hessian_bsr_i_msoa(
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
    idx_t **proteus_elements = permuted_connectivity_table<idx_t, 8>((cudaStream_t)stream);
    if (!proteus_elements) return SFEM_FAILURE;
    const ConnectivityOrder<8> proteus_elements_order{{0, 1, 3, 2, 4, 5, 7, 6}};
    permute_connectivity<idx_t, 8><<<1, 8, 0, (cudaStream_t)stream>>>(elements, proteus_elements_order, proteus_elements);
    return cu_laplace_proteus_hex8_hessian_bsr_i_msoa(scalar_bytes, values_bytes, nelements, nnodes, proteus_elements, points, kappa, rowptr, colidx, values, stream);
}

extern "C" int cu_laplace_hex8_objective_steps_i_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_objective_steps_i_msoa_in_order(scalar_bytes, nelements, nnodes, elements, points, kappa, u_stride, ux, h_stride, hx, nsteps, steps, value, sums, order, stream);
}

extern "C" int cu_laplace_hex8_apply_a_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_apply_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, h_stride, hx, out_stride, outx, order, stream);
}

extern "C" int cu_laplace_hex8_gradient_a_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_gradient_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, ux, out_stride, outx, order, stream);
}

extern "C" int cu_laplace_hex8_hessian_block_diag_sym_a_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_hessian_block_diag_sym_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, values, order, stream);
}

extern "C" int cu_laplace_hex8_hessian_bsr_a_msoa(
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
    idx_t **proteus_elements = permuted_connectivity_table<idx_t, 8>((cudaStream_t)stream);
    if (!proteus_elements) return SFEM_FAILURE;
    const ConnectivityOrder<8> proteus_elements_order{{0, 1, 3, 2, 4, 5, 7, 6}};
    permute_connectivity<idx_t, 8><<<1, 8, 0, (cudaStream_t)stream>>>(elements, proteus_elements_order, proteus_elements);
    return cu_laplace_proteus_hex8_hessian_bsr_a_msoa(scalar_bytes, values_bytes, nelements, nnodes, proteus_elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, rowptr, colidx, values, stream);
}

extern "C" int cu_laplace_hex8_objective_steps_a_msoa(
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
    static constexpr int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    return cu_laplace_proteus_hex8_objective_steps_a_msoa_in_order(scalar_bytes, nelements, nnodes, elements, g_met0, g_met1, g_met2, g_met3, g_met4, g_met5, kappa, u_stride, ux, h_stride, hx, nsteps, steps, value, sums, order, stream);
}

extern "C" int cu_laplace_hex8_apply_macro_i_msoa(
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
    return cu_laplace_proteus_hex8_apply_macro_i_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, points, kappa, h_stride, hx, out_stride, outx, stream);
}

extern "C" int cu_laplace_hex8_gradient_macro_i_msoa(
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
    return cu_laplace_proteus_hex8_gradient_macro_i_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, points, kappa, u_stride, ux, out_stride, outx, stream);
}

extern "C" int cu_laplace_hex8_hessian_block_diag_sym_macro_i_msoa(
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
    return cu_laplace_proteus_hex8_hessian_block_diag_sym_macro_i_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, points, kappa, out_stride, out0, stream);
}

extern "C" int cu_laplace_hex8_objective_steps_macro_i_msoa(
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
    return cu_laplace_proteus_hex8_objective_steps_macro_i_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, points, kappa, u_stride, ux, h_stride, hx, nsteps, steps, value, sums, stream);
}

extern "C" int cu_laplace_hex8_apply_macro_a_msoa(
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
    return cu_laplace_proteus_hex8_apply_macro_a_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, g_mets, kappa, h_stride, hx, out_stride, outx, stream);
}

extern "C" int cu_laplace_hex8_gradient_macro_a_msoa(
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
    return cu_laplace_proteus_hex8_gradient_macro_a_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, g_mets, kappa, u_stride, ux, out_stride, outx, stream);
}

extern "C" int cu_laplace_hex8_hessian_block_diag_sym_macro_a_msoa(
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
    return cu_laplace_proteus_hex8_hessian_block_diag_sym_macro_a_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, g_mets, kappa, out_stride, out0, stream);
}

extern "C" int cu_laplace_hex8_hessian_bsr_macro_a_msoa(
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
    return cu_laplace_proteus_hex8_hessian_bsr_macro_a_msoa(scalar_bytes, values_bytes, level, nelements, nnodes, macro_elements, g_mets, kappa, rowptr, colidx, values, stream);
}

extern "C" int cu_laplace_hex8_objective_steps_macro_a_msoa(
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
    return cu_laplace_proteus_hex8_objective_steps_macro_a_msoa(scalar_bytes, level, nelements, nnodes, macro_elements, g_mets, kappa, u_stride, ux, h_stride, hx, nsteps, steps, value, sums, stream);
}

extern "C" const sfem::codegen::KernelDiagnostics * cu_laplace_hex8_apply_soa_diagnostics(
        void
) {
    return cu_laplace_proteus_hex8_apply_soa_diagnostics();
}

extern "C" const sfem::codegen::KernelDiagnostics * cu_laplace_hex8_gradient_soa_diagnostics(
        void
) {
    return cu_laplace_proteus_hex8_gradient_soa_diagnostics();
}

extern "C" const sfem::codegen::KernelDiagnostics * cu_laplace_hex8_objective_soa_diagnostics(
        void
) {
    return cu_laplace_proteus_hex8_objective_soa_diagnostics();
}
