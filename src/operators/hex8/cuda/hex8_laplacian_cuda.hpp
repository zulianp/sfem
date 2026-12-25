#ifndef CU_HEX8_LAPLACIAN_H
#define CU_HEX8_LAPLACIAN_H

#include <stddef.h>
#include "sfem_base.hpp"
#include "sfem_defs.hpp"

#ifdef __cplusplus
extern "C" {
#endif

int cu_affine_hex8_laplacian_apply(const ptrdiff_t                 nelements,
                                   idx_t **const SFEM_RESTRICT     elements,
                                   const ptrdiff_t                 fff_stride,
                                   const void *const SFEM_RESTRICT fff,
                                   const enum smesh::PrimitiveType             real_type_xy,
                                   const void *const SFEM_RESTRICT x,
                                   void *const SFEM_RESTRICT       y,
                                   void                           *stream);

int cu_affine_hex8_laplacian_diag(const ptrdiff_t                 nelements,
                                  idx_t **const SFEM_RESTRICT     elements,
                                  const ptrdiff_t                 fff_stride,
                                  const void *const SFEM_RESTRICT fff,
                                  const enum smesh::PrimitiveType             real_type_xy,
                                  void *const SFEM_RESTRICT       diag,
                                  void                           *stream);

/// values += A; with a level the elements are semi-structured, and A is that of their micro elements.
int cu_affine_hex8_laplacian_crs(const int                          level,
                                 const ptrdiff_t                    nelements,
                                 idx_t **const SFEM_RESTRICT        elements,
                                 const ptrdiff_t                    fff_stride,
                                 const void *const SFEM_RESTRICT    fff,
                                 const count_t *const SFEM_RESTRICT rowptr,
                                 const idx_t *const SFEM_RESTRICT   colidx,
                                 const enum smesh::PrimitiveType    real_type,
                                 void *const SFEM_RESTRICT          values,
                                 void                              *stream);

int cu_affine_hex8_laplacian_crs_sym(const ptrdiff_t                    nelements,
                                     idx_t **const SFEM_RESTRICT        elements,
                                     const ptrdiff_t                    fff_stride,
                                     const void *const SFEM_RESTRICT    fff,
                                     const count_t *const SFEM_RESTRICT rowptr,
                                     const idx_t *const SFEM_RESTRICT   colidx,
                                     const enum smesh::PrimitiveType                real_type,
                                     void *const SFEM_RESTRICT          diag,
                                     void *const SFEM_RESTRICT          offdiag,
                                     void                              *stream);

#ifdef __cplusplus
}
#endif
#endif  // CU_HEX8_LAPLACIAN_H
