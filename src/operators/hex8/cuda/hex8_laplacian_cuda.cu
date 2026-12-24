#include "hex8_laplacian_cuda.hpp"

#include "hex8_laplacian_inline_cuda.hpp"
#include "sfem_cuda_base.hpp"

#ifndef MAX
#define MAX(a, b) ((a) >= (b) ? (a) : (b))
#endif

template <typename real_t>
__global__ void cu_affine_hex8_laplacian_apply_kernel(const ptrdiff_t                          nelements,
                                                      idx_t **const SFEM_RESTRICT              elements,
                                                      const ptrdiff_t                          fff_stride,
                                                      const cu_jacobian_t *const SFEM_RESTRICT g_fff,
                                                      const real_t *const SFEM_RESTRICT        u,
                                                      real_t *const SFEM_RESTRICT              values) {
    for (ptrdiff_t e = blockIdx.x * blockDim.x + threadIdx.x; e < nelements; e += blockDim.x * gridDim.x) {
        idx_t         ev[8];
        accumulator_t element_vector[8];
        scalar_t      element_u[8];
        scalar_t      fff[6];

        for (int v = 0; v < 8; ++v) {
            ev[v] = elements[v][e];
        }

        for (int d = 0; d < 6; d++) {
            fff[d] = g_fff[d * fff_stride + e];
        }

        for (int v = 0; v < 8; ++v) {
            element_u[v] = u[ev[v]];
        }

#if 1
        cu_hex8_laplacian_apply_fff_integral(fff, element_u, element_vector);
#else
        // Higher numerical error in MG galerkin test
        cu_hex8_laplacian_apply_add_fff_trick(fff, element_u, element_vector);
#endif

        for (int edof_i = 0; edof_i < 8; ++edof_i) {
            const idx_t dof_i = ev[edof_i];
            atomicAdd(&values[dof_i], element_vector[edof_i]);
        }
    }
}

template <typename T>
static int cu_affine_hex8_laplacian_apply_tpl(const ptrdiff_t                          nelements,
                                              idx_t **const SFEM_RESTRICT              elements,
                                              const ptrdiff_t                          fff_stride,
                                              const cu_jacobian_t *const SFEM_RESTRICT fff,
                                              const T *const                           x,
                                              T *const                                 y,
                                              void                                    *stream) {
    SFEM_DEBUG_SYNCHRONIZE(stream);

    // Hand tuned
    int block_size = 128;
#ifdef SFEM_USE_OCCUPANCY_MAX_POTENTIAL
    {
        int min_grid_size;
        cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, cu_affine_hex8_laplacian_apply_kernel<T>, 0, 0);
    }
#endif  // SFEM_USE_OCCUPANCY_MAX_POTENTIAL

    const ptrdiff_t n_blocks = MAX(ptrdiff_t(1), (nelements + block_size - 1) / block_size);

    cu_affine_hex8_laplacian_apply_kernel<<<n_blocks, block_size, 0, (cudaStream_t)stream>>>(
            nelements, elements, fff_stride, fff, x, y);

    return sfem::launch_status(stream, __func__);
}

extern int cu_affine_hex8_laplacian_apply(const ptrdiff_t                 nelements,
                                          idx_t **const SFEM_RESTRICT     elements,
                                          const ptrdiff_t                 fff_stride,
                                          const void *const SFEM_RESTRICT fff,
                                          const enum smesh::PrimitiveType real_type_xy,
                                          const void *const               x,
                                          void *const                     y,
                                          void                           *stream) {
    switch (real_type_xy) {
        case smesh::SMESH_DEFAULT: {
            return cu_affine_hex8_laplacian_apply_tpl(
                    nelements, elements, fff_stride, (cu_jacobian_t *)fff, (real_t *)x, (real_t *)y, stream);
        }
        case smesh::SMESH_FLOAT32: {
            return cu_affine_hex8_laplacian_apply_tpl(
                    nelements, elements, fff_stride, (cu_jacobian_t *)fff, (float *)x, (float *)y, stream);
        }
        case smesh::SMESH_FLOAT64: {
            return cu_affine_hex8_laplacian_apply_tpl(
                    nelements, elements, fff_stride, (cu_jacobian_t *)fff, (double *)x, (double *)y, stream);
        }
        default: {
            SFEM_ERROR("[Error] cu_hex8_laplacian_apply: not implemented for type %s (code %d)\n",
                       smesh::to_string(real_type_xy).data(),
                       real_type_xy);
            return SFEM_FAILURE;
        }
    }
}

template <typename T>
__global__ void cu_affine_hex8_laplacian_crs_sym_kernel(const ptrdiff_t                          nelements,
                                                        idx_t **const SFEM_RESTRICT              elements,
                                                        const ptrdiff_t                          fff_stride,
                                                        const cu_jacobian_t *const SFEM_RESTRICT g_fff,
                                                        const count_t *const SFEM_RESTRICT       rowptr,
                                                        const idx_t *const SFEM_RESTRICT         colidx,
                                                        T *const SFEM_RESTRICT                   diag,
                                                        T *const SFEM_RESTRICT                   offdiag) {
    for (ptrdiff_t e = blockIdx.x * blockDim.x + threadIdx.x; e < nelements; e += blockDim.x * gridDim.x) {
        idx_t    ev[8];
        scalar_t fff[6];

        for (int v = 0; v < 8; ++v) {
            ev[v] = elements[v][e];
        }

        for (int d = 0; d < 6; d++) {
            fff[d] = g_fff[d * fff_stride + e];
        }

        T element_matrix[8 * 8];
        cu_hex8_laplacian_matrix_fff_integral(fff, element_matrix);

        for (int edof_i = 0; edof_i < 8; ++edof_i) {
            atomicAdd(&diag[ev[edof_i]], element_matrix[edof_i * 8 + edof_i]);
        }

        // Assemble the upper-triangular part of the matrix
        for (int edof_i = 0; edof_i < 8; edof_i++) {
            // For each row we find the corresponding entries in the off-diag
            // We select the entries associated with ev[row] < ev[col]
            const int    lenrow = rowptr[ev[edof_i] + 1] - rowptr[ev[edof_i]];
            const idx_t *cols   = &colidx[rowptr[ev[edof_i]]];
            // Find the columns associated with the current row and mask what is not found with
            // -1
            idx_t ks[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            for (int i = 0; i < lenrow; i++) {
                for (int k = 0; k < 8; k++) {
                    if (cols[i] == ev[k]) {
                        ks[k] = i;
                        break;
                    }
                }
            }

            for (int edof_j = 0; edof_j < 8; edof_j++) {
                if (ev[edof_j] > ev[edof_i]) {
                    assert(ks[edof_j] != SFEM_IDX_INVALID);
                    atomicAdd(&offdiag[rowptr[ev[edof_i]] + ks[edof_j]], element_matrix[edof_i * 8 + edof_j]);
                }
            }
        }
    }
}

template <typename T>
static int cu_affine_hex8_laplacian_crs_sym_tpl(const ptrdiff_t                          nelements,
                                                idx_t **const SFEM_RESTRICT              elements,
                                                const ptrdiff_t                          fff_stride,
                                                const cu_jacobian_t *const SFEM_RESTRICT fff,
                                                const count_t *const SFEM_RESTRICT       rowptr,
                                                const idx_t *const SFEM_RESTRICT         colidx,
                                                T *const SFEM_RESTRICT                   diag,
                                                T *const SFEM_RESTRICT                   offdiag,
                                                void                                    *stream) {
    // Hand tuned
    int block_size = 128;
#ifdef SFEM_USE_OCCUPANCY_MAX_POTENTIAL
    {
        int min_grid_size;
        cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, cu_affine_hex8_laplacian_crs_sym_kernel<T>, 0, 0);
    }
#endif  // SFEM_USE_OCCUPANCY_MAX_POTENTIAL

    const ptrdiff_t n_blocks = MAX(ptrdiff_t(1), (nelements + block_size - 1) / block_size);

    cu_affine_hex8_laplacian_crs_sym_kernel<<<n_blocks, block_size, 0, (cudaStream_t)stream>>>(
            nelements, elements, fff_stride, fff, rowptr, colidx, diag, offdiag);

    return sfem::launch_status(stream, __func__);
}

extern int cu_affine_hex8_laplacian_crs_sym(const ptrdiff_t                    nelements,
                                            idx_t **const SFEM_RESTRICT        elements,
                                            const ptrdiff_t                    fff_stride,
                                            const void *const SFEM_RESTRICT    fff,
                                            const count_t *const SFEM_RESTRICT rowptr,
                                            const idx_t *const SFEM_RESTRICT   colidx,
                                            const enum smesh::PrimitiveType    real_type,
                                            void *const SFEM_RESTRICT          diag,
                                            void *const SFEM_RESTRICT          offdiag,
                                            void                              *stream) {
    switch (real_type) {
        case smesh::SMESH_DEFAULT: {
            return cu_affine_hex8_laplacian_crs_sym_tpl(nelements,
                                                        elements,
                                                        fff_stride,
                                                        (cu_jacobian_t *)fff,
                                                        rowptr,
                                                        colidx,
                                                        (real_t *)diag,
                                                        (real_t *)offdiag,
                                                        stream);
        }
        case smesh::SMESH_FLOAT32: {
            return cu_affine_hex8_laplacian_crs_sym_tpl(nelements,
                                                        elements,
                                                        fff_stride,
                                                        (cu_jacobian_t *)fff,
                                                        rowptr,
                                                        colidx,
                                                        (float *)diag,
                                                        (float *)offdiag,
                                                        stream);
        }
        case smesh::SMESH_FLOAT64: {
            return cu_affine_hex8_laplacian_crs_sym_tpl(nelements,
                                                        elements,
                                                        fff_stride,
                                                        (cu_jacobian_t *)fff,
                                                        rowptr,
                                                        colidx,
                                                        (double *)diag,
                                                        (double *)offdiag,
                                                        stream);
        }
        default: {
            SFEM_ERROR(
                    "[Error] cu_hex8_laplacian_apply: not implemented for type %s (code "
                    "%d)\n",
                    smesh::to_string(real_type).data(),
                    real_type);
            return SFEM_FAILURE;
        }
    }
}

template <typename real_t>
__global__ void cu_affine_hex8_laplacian_diag_kernel(const ptrdiff_t                          nelements,
                                                     idx_t **const SFEM_RESTRICT              elements,
                                                     const ptrdiff_t                          fff_stride,
                                                     const cu_jacobian_t *const SFEM_RESTRICT g_fff,
                                                     real_t *const SFEM_RESTRICT              diag) {
    for (ptrdiff_t e = blockIdx.x * blockDim.x + threadIdx.x; e < nelements; e += blockDim.x * gridDim.x) {
        idx_t         ev[8];
        accumulator_t element_diag[8];
        scalar_t      fff[6];

        for (int v = 0; v < 8; ++v) {
            ev[v] = elements[v][e];
        }

        for (int d = 0; d < 6; d++) {
            fff[d] = g_fff[d * fff_stride + e];
        }

        cu_hex8_laplacian_diag_fff_integral(fff, element_diag);

        for (int edof_i = 0; edof_i < 8; ++edof_i) {
            atomicAdd(&diag[ev[edof_i]], element_diag[edof_i]);
        }
    }
}

template <typename T>
static int cu_affine_hex8_laplacian_diag_tpl(const ptrdiff_t                          nelements,
                                             idx_t **const SFEM_RESTRICT              elements,
                                             const ptrdiff_t                          fff_stride,
                                             const cu_jacobian_t *const SFEM_RESTRICT fff,
                                             T *const                                 diag,
                                             void                                    *stream) {
    SFEM_DEBUG_SYNCHRONIZE(stream);

    int block_size = 128;
#ifdef SFEM_USE_OCCUPANCY_MAX_POTENTIAL
    {
        int min_grid_size;
        cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, cu_affine_hex8_laplacian_diag_kernel<T>, 0, 0);
    }
#endif

    const ptrdiff_t n_blocks = MAX(ptrdiff_t(1), (nelements + block_size - 1) / (ptrdiff_t)block_size);

    cu_affine_hex8_laplacian_diag_kernel<<<n_blocks, block_size, 0, (cudaStream_t)stream>>>(
            nelements, elements, fff_stride, fff, diag);

    return sfem::launch_status(stream, __func__);
}

extern int cu_affine_hex8_laplacian_diag(const ptrdiff_t                 nelements,
                                         idx_t **const SFEM_RESTRICT     elements,
                                         const ptrdiff_t                 fff_stride,
                                         const void *const SFEM_RESTRICT fff,
                                         const enum smesh::PrimitiveType real_type_xy,
                                         void *const SFEM_RESTRICT       diag,
                                         void                           *stream) {
    switch (real_type_xy) {
        case smesh::SMESH_DEFAULT: {
            return cu_affine_hex8_laplacian_diag_tpl(
                    nelements, elements, fff_stride, (cu_jacobian_t *)fff, (real_t *)diag, stream);
        }
        case smesh::SMESH_FLOAT32: {
            return cu_affine_hex8_laplacian_diag_tpl(
                    nelements, elements, fff_stride, (cu_jacobian_t *)fff, (float *)diag, stream);
        }
        case smesh::SMESH_FLOAT64: {
            return cu_affine_hex8_laplacian_diag_tpl(
                    nelements, elements, fff_stride, (cu_jacobian_t *)fff, (double *)diag, stream);
        }
        default: {
            SFEM_ERROR("[Error] cu_affine_hex8_laplacian_diag: not implemented for type %s (code %d)\n",
                       smesh::to_string(real_type_xy).data(),
                       real_type_xy);
            return SFEM_FAILURE;
        }
    }
}
