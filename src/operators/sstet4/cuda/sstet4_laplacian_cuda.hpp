#ifndef SFEM_SSTET4_LAPLACIAN_CUDA_HPP
#define SFEM_SSTET4_LAPLACIAN_CUDA_HPP

#include <stddef.h>

#include "sfem_base.hpp"
#include "sfem_defs.hpp"

#ifdef __cplusplus
extern "C" {
#endif

/// y += A x on affine tetrahedra with a lattice, by the table of their level (SSTet4LaplacianStencil, its
/// arrays on the device) and the elements' metrics, entry d of element e at fff[d * fff_stride + e].
int cu_sstet4_laplacian_apply(const int                           level,
                              const int                           nxe,
                              const int                           n_weights,
                              const int *const SFEM_RESTRICT      rowptr,
                              const int *const SFEM_RESTRICT      entries,
                              const int *const SFEM_RESTRICT      coeffs,
                              const ptrdiff_t                     nelements,
                              idx_t **const SFEM_RESTRICT         elements,
                              const ptrdiff_t                     fff_stride,
                              const void *const SFEM_RESTRICT     fff,
                              const enum smesh::PrimitiveType     real_type,
                              const void *const SFEM_RESTRICT     x,
                              void *const SFEM_RESTRICT           y,
                              void                               *stream);

/// values += diag(A)
int cu_sstet4_laplacian_diag(const int                           level,
                             const int                           nxe,
                             const int *const SFEM_RESTRICT      diag,
                             const int *const SFEM_RESTRICT      coeffs,
                             const ptrdiff_t                     nelements,
                             idx_t **const SFEM_RESTRICT         elements,
                             const ptrdiff_t                     fff_stride,
                             const void *const SFEM_RESTRICT     fff,
                             const enum smesh::PrimitiveType     real_type,
                             void *const SFEM_RESTRICT           values,
                             void                               *stream);

/// values += A in a matrix that has the couplings of the lattice nodes
int cu_sstet4_laplacian_crs(const int                          level,
                            const int                          nxe,
                            const int *const SFEM_RESTRICT     rowptr,
                            const int *const SFEM_RESTRICT     entries,
                            const int *const SFEM_RESTRICT     coeffs,
                            const ptrdiff_t                    nelements,
                            idx_t **const SFEM_RESTRICT        elements,
                            const ptrdiff_t                    fff_stride,
                            const void *const SFEM_RESTRICT    fff,
                            const count_t *const SFEM_RESTRICT matrix_rowptr,
                            const idx_t *const SFEM_RESTRICT   matrix_colidx,
                            const enum smesh::PrimitiveType    real_type,
                            void *const SFEM_RESTRICT          values,
                            void                              *stream);

#ifdef __cplusplus
}
#endif

#endif  // SFEM_SSTET4_LAPLACIAN_CUDA_HPP
