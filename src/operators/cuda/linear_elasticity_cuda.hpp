#ifndef LINEAR_ELASTICITY_INCORE_CUDA_H
#define LINEAR_ELASTICITY_INCORE_CUDA_H

#include <stddef.h>

#include "boundary_condition.hpp"
#include "sfem_base.hpp"

#include "tet4_linear_elasticity_cuda.hpp"

#ifdef __cplusplus
extern "C" {
#endif

int cu_linear_elasticity_apply(const smesh::ElemType             element_type,
                               const ptrdiff_t                 nelements,
                               idx_t **const SFEM_RESTRICT     elements,
                               const ptrdiff_t                 jacobian_stride,
                               const void *const SFEM_RESTRICT jacobian_adjugate,
                               const void *const SFEM_RESTRICT jacobian_determinant,
                               const real_t                    mu,
                               const real_t                    lambda,
                               const enum smesh::PrimitiveType             real_type,
                               const real_t *const             d_x,
                               real_t *const                   d_y,
                               void                           *stream);

int cu_linear_elasticity_diag(const smesh::ElemType             element_type,
                              const ptrdiff_t                 nelements,
                              idx_t **const SFEM_RESTRICT     elements,
                              const ptrdiff_t                 jacobian_stride,
                              const void *const SFEM_RESTRICT jacobian_adjugate,
                              const void *const SFEM_RESTRICT jacobian_determinant,
                              const real_t                    mu,
                              const real_t                    lambda,
                              const enum smesh::PrimitiveType             real_type,
                              real_t *const                   d_t,
                              void                           *stream);

// Block sparse row (BSR) https://docs.nvidia.com/cuda/cusparse/index.html#cusparse-storage-formats
int cu_linear_elasticity_bsr(const smesh::ElemType                element_type,
                             const ptrdiff_t                    nelements,
                             idx_t **const SFEM_RESTRICT        elements,
                             const ptrdiff_t                    jacobian_stride,
                             const void *const SFEM_RESTRICT    jacobian_adjugate,
                             const void *const SFEM_RESTRICT    jacobian_determinant,
                             const real_t                       mu,
                             const real_t                       lambda,
                             const enum smesh::PrimitiveType                real_type,
                             const count_t *const SFEM_RESTRICT rowptr,
                             const idx_t *const SFEM_RESTRICT   colidx,
                             void *const SFEM_RESTRICT          values,
                             void                              *stream);

/// Whether cu_linear_elasticity_block_diag_sym_aos has a kernel for the element.
bool cu_linear_elasticity_block_diag_sym_supported(const smesh::ElemType element_type);

int cu_linear_elasticity_block_diag_sym_aos(const smesh::ElemType             element_type,
                                            const ptrdiff_t                 nelements,
                                            idx_t **const SFEM_RESTRICT     elements,
                                            const ptrdiff_t                 jacobian_stride,
                                            const void *const SFEM_RESTRICT jacobian_adjugate,
                                            const void *const SFEM_RESTRICT jacobian_determinant,
                                            const real_t                    mu,
                                            const real_t                    lambda,
                                            const enum smesh::PrimitiveType             real_type,
                                            void *const                     out,
                                            void                           *stream);

#ifdef __cplusplus
}
#endif
#endif  // LINEAR_ELASTICITY_INCORE_CUDA_H
