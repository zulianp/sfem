#include "sstet4_transfer_cuda.hpp"

#include "sfem_cuda_base.hpp"

namespace {
    constexpr int THREADS_PER_BLOCK = 128;

    /// A thread per macro element and fine node; those of one node, whose rows and weights are the same,
    /// are neighbours.
    ptrdiff_t transfer_grid(const ptrdiff_t nelements, const int fine_nxe) {
        return (nelements * fine_nxe + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    }
}  // namespace

template <typename T>
__global__ void cu_sstet4_prolongate_kernel(const ptrdiff_t                nelements,
                                            const int                      fine_nxe,
                                            const int *const SFEM_RESTRICT coarse_nodes,
                                            const T *const SFEM_RESTRICT   weights,
                                            idx_t **const SFEM_RESTRICT    coarse_elements,
                                            idx_t **const SFEM_RESTRICT    fine_elements,
                                            const int                      block_size,
                                            const T *const SFEM_RESTRICT   coarse,
                                            T *const SFEM_RESTRICT         fine) {
    const ptrdiff_t k = blockIdx.x * (ptrdiff_t)blockDim.x + threadIdx.x;
    if (k >= nelements * fine_nxe) return;
    const ptrdiff_t i   = k / nelements;
    const ptrdiff_t e   = k - i * nelements;
    const ptrdiff_t row = fine_elements[i][e];

    ptrdiff_t from[4];
    for (int c = 0; c < 4; ++c) from[c] = coarse_elements[coarse_nodes[4 * i + c]][e];
    for (int d = 0; d < block_size; ++d) {
        T value = 0;
        for (int c = 0; c < 4; ++c) value += weights[4 * i + c] * coarse[from[c] * block_size + d];
        fine[row * block_size + d] = value;
    }
}

template <typename T>
__global__ void cu_sstet4_restrict_kernel(const ptrdiff_t                     nelements,
                                          const int                           fine_nxe,
                                          const int *const SFEM_RESTRICT      coarse_nodes,
                                          const T *const SFEM_RESTRICT        weights,
                                          idx_t **const SFEM_RESTRICT         coarse_elements,
                                          idx_t **const SFEM_RESTRICT         fine_elements,
                                          const uint16_t *const SFEM_RESTRICT incidence,
                                          const int                           block_size,
                                          const T *const SFEM_RESTRICT        fine,
                                          T *const SFEM_RESTRICT              coarse) {
    const ptrdiff_t k = blockIdx.x * (ptrdiff_t)blockDim.x + threadIdx.x;
    if (k >= nelements * fine_nxe) return;
    const ptrdiff_t i   = k / nelements;
    const ptrdiff_t e   = k - i * nelements;
    const ptrdiff_t row = fine_elements[i][e];

    for (int c = 0; c < 4; ++c) {
        const T weight = weights[4 * i + c];
        if (weight == 0) continue;
        const T         share = weight / incidence[row];
        const ptrdiff_t to    = coarse_elements[coarse_nodes[4 * i + c]][e];
        for (int d = 0; d < block_size; ++d) atomicAdd(&coarse[to * block_size + d], share * fine[row * block_size + d]);
    }
}

template <typename T>
static int cu_sstet4_prolongate_tpl(const ptrdiff_t  nelements,
                                    const int        fine_nxe,
                                    const int *const coarse_nodes,
                                    const T *const   weights,
                                    idx_t **const    coarse_elements,
                                    idx_t **const    fine_elements,
                                    const int        block_size,
                                    const T *const   coarse,
                                    T *const         fine,
                                    void            *stream) {
    if (nelements == 0) return SFEM_SUCCESS;
    SFEM_DEBUG_SYNCHRONIZE(stream);
    cu_sstet4_prolongate_kernel<T><<<transfer_grid(nelements, fine_nxe), THREADS_PER_BLOCK, 0, (cudaStream_t)stream>>>(
            nelements, fine_nxe, coarse_nodes, weights, coarse_elements, fine_elements, block_size, coarse, fine);
    SFEM_CHECK_LAUNCH(stream);
    return SFEM_SUCCESS;
}

template <typename T>
static int cu_sstet4_restrict_tpl(const ptrdiff_t       nelements,
                                  const int             fine_nxe,
                                  const int *const      coarse_nodes,
                                  const T *const        weights,
                                  idx_t **const         coarse_elements,
                                  idx_t **const         fine_elements,
                                  const uint16_t *const incidence,
                                  const int             block_size,
                                  const T *const        fine,
                                  T *const              coarse,
                                  void                 *stream) {
    if (nelements == 0) return SFEM_SUCCESS;
    SFEM_DEBUG_SYNCHRONIZE(stream);
    cu_sstet4_restrict_kernel<T><<<transfer_grid(nelements, fine_nxe), THREADS_PER_BLOCK, 0, (cudaStream_t)stream>>>(
            nelements, fine_nxe, coarse_nodes, weights, coarse_elements, fine_elements, incidence, block_size, fine, coarse);
    SFEM_CHECK_LAUNCH(stream);
    return SFEM_SUCCESS;
}

#define SSTET4_TRANSFER_DISPATCH(CALL)                                                                \
    switch (real_type) {                                                                              \
        case smesh::SMESH_DEFAULT: {                                                                  \
            using T = real_t;                                                                         \
            return CALL;                                                                              \
        }                                                                                             \
        case smesh::SMESH_FLOAT32: {                                                                  \
            using T = float;                                                                          \
            return CALL;                                                                              \
        }                                                                                             \
        case smesh::SMESH_FLOAT64: {                                                                  \
            using T = double;                                                                         \
            return CALL;                                                                              \
        }                                                                                             \
        default: {                                                                                    \
            SFEM_ERROR("%s: not implemented for type %s (code %d)\n",                                 \
                       __func__,                                                                      \
                       smesh::to_string(real_type).data(),                                            \
                       real_type);                                                                    \
            return SFEM_FAILURE;                                                                      \
        }                                                                                             \
    }

extern int cu_sstet4_prolongate(const ptrdiff_t                     nelements,
                                const int                           fine_nxe,
                                const int *const SFEM_RESTRICT      coarse_nodes,
                                const void *const SFEM_RESTRICT     weights,
                                idx_t **const SFEM_RESTRICT         coarse_elements,
                                idx_t **const SFEM_RESTRICT         fine_elements,
                                const int                           block_size,
                                const enum smesh::PrimitiveType     real_type,
                                const void *const SFEM_RESTRICT     coarse,
                                void *const SFEM_RESTRICT           fine,
                                void                               *stream) {
    SSTET4_TRANSFER_DISPATCH(cu_sstet4_prolongate_tpl<T>(nelements,
                                                         fine_nxe,
                                                         coarse_nodes,
                                                         (const T *)weights,
                                                         coarse_elements,
                                                         fine_elements,
                                                         block_size,
                                                         (const T *)coarse,
                                                         (T *)fine,
                                                         stream))
}

extern int cu_sstet4_restrict(const ptrdiff_t                     nelements,
                              const int                           fine_nxe,
                              const int *const SFEM_RESTRICT      coarse_nodes,
                              const void *const SFEM_RESTRICT     weights,
                              idx_t **const SFEM_RESTRICT         coarse_elements,
                              idx_t **const SFEM_RESTRICT         fine_elements,
                              const uint16_t *const SFEM_RESTRICT incidence,
                              const int                           block_size,
                              const enum smesh::PrimitiveType     real_type,
                              const void *const SFEM_RESTRICT     fine,
                              void *const SFEM_RESTRICT           coarse,
                              void                               *stream) {
    SSTET4_TRANSFER_DISPATCH(cu_sstet4_restrict_tpl<T>(nelements,
                                                       fine_nxe,
                                                       coarse_nodes,
                                                       (const T *)weights,
                                                       coarse_elements,
                                                       fine_elements,
                                                       incidence,
                                                       block_size,
                                                       (const T *)fine,
                                                       (T *)coarse,
                                                       stream))
}
