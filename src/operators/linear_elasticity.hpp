#ifndef LINEAR_ELASTICITY_H
#define LINEAR_ELASTICITY_H

#include <stddef.h>
#include "sfem_base.hpp"
#include "sfem_defs.hpp"

#ifdef __cplusplus
extern "C" {
#endif

//////////////////////////
// Structure of arrays
//////////////////////////

int linear_elasticity_assemble_value_soa(const smesh::ElemType              element_type,
                                         const ptrdiff_t                    nelements,
                                         const ptrdiff_t                    nnodes,
                                         idx_t **const SFEM_RESTRICT        elems,
                                         geom_t **const SFEM_RESTRICT       xyz,
                                         const real_t                       mu,
                                         const real_t                       lambda,
                                         const real_t **const SFEM_RESTRICT u,
                                         real_t *const SFEM_RESTRICT        value);

int linear_elasticity_assemble_gradient_soa(const smesh::ElemType              element_type,
                                            const ptrdiff_t                    nelements,
                                            const ptrdiff_t                    nnodes,
                                            idx_t **const SFEM_RESTRICT        elems,
                                            geom_t **const SFEM_RESTRICT       xyz,
                                            const real_t                       mu,
                                            const real_t                       lambda,
                                            const real_t **const SFEM_RESTRICT u,
                                            real_t **const SFEM_RESTRICT       values);

int linear_elasticity_crs_soa(const smesh::ElemType              element_type,
                              const ptrdiff_t                    nelements,
                              const ptrdiff_t                    nnodes,
                              idx_t **const SFEM_RESTRICT        elems,
                              geom_t **const SFEM_RESTRICT       xyz,
                              const real_t                       mu,
                              const real_t                       lambda,
                              const count_t *const SFEM_RESTRICT rowptr,
                              const idx_t *const SFEM_RESTRICT   colidx,
                              real_t **const SFEM_RESTRICT       values);

int linear_elasticity_assemble_diag_aos(const smesh::ElemType        element_type,
                                        const ptrdiff_t              nelements,
                                        const ptrdiff_t              nnodes,
                                        idx_t **const SFEM_RESTRICT  elems,
                                        geom_t **const SFEM_RESTRICT xyz,
                                        const real_t                 mu,
                                        const real_t                 lambda,
                                        real_t *const SFEM_RESTRICT  values);

int linear_elasticity_apply_soa(const smesh::ElemType              element_type,
                                const ptrdiff_t                    nelements,
                                const ptrdiff_t                    nnodes,
                                idx_t **const SFEM_RESTRICT        elems,
                                geom_t **const SFEM_RESTRICT       xyz,
                                const real_t                       mu,
                                const real_t                       lambda,
                                const real_t **const SFEM_RESTRICT u,
                                real_t **const SFEM_RESTRICT       values);

//////////////////////////
// Array of structures
//////////////////////////

int linear_elasticity_assemble_value_aos(const smesh::ElemType             element_type,
                                         const ptrdiff_t                   nelements,
                                         const ptrdiff_t                   nnodes,
                                         idx_t **const SFEM_RESTRICT       elems,
                                         geom_t **const SFEM_RESTRICT      xyz,
                                         const real_t                      mu,
                                         const real_t                      lambda,
                                         const real_t *const SFEM_RESTRICT u,
                                         real_t *const SFEM_RESTRICT       value);

int linear_elasticity_assemble_gradient_aos(const smesh::ElemType             element_type,
                                            const ptrdiff_t                   nelements,
                                            const ptrdiff_t                   nnodes,
                                            idx_t **const SFEM_RESTRICT       elems,
                                            geom_t **const SFEM_RESTRICT      xyz,
                                            const real_t                      mu,
                                            const real_t                      lambda,
                                            const real_t *const SFEM_RESTRICT u,
                                            real_t *const SFEM_RESTRICT       values);

int linear_elasticity_crs_aos(const smesh::ElemType              element_type,
                              const ptrdiff_t                    nelements,
                              const ptrdiff_t                    nnodes,
                              idx_t **const SFEM_RESTRICT        elems,
                              geom_t **const SFEM_RESTRICT       xyz,
                              const real_t                       mu,
                              const real_t                       lambda,
                              const count_t *const SFEM_RESTRICT rowptr,
                              const idx_t *const SFEM_RESTRICT   colidx,
                              real_t *const SFEM_RESTRICT        values);

/// Isoparametric apply using explicit mesh coordinates @c xyz (full quadrature / geometry from points).
int linear_elasticity_apply_aos(const smesh::ElemType             element_type,
                                const ptrdiff_t                   nelements,
                                const ptrdiff_t                   nnodes,
                                idx_t **const SFEM_RESTRICT       elements,
                                geom_t **const SFEM_RESTRICT      xyz,
                                const real_t                      mu,
                                const real_t                      lambda,
                                const real_t *const SFEM_RESTRICT u,
                                real_t *const SFEM_RESTRICT       values);

/// In the caller's parallel region (sfem_team.h): every thread calls it.
int linear_elasticity_apply_aos_team(const smesh::ElemType             element_type,
                                     const ptrdiff_t                   nelements,
                                     const ptrdiff_t                   nnodes,
                                     idx_t **const SFEM_RESTRICT       elements,
                                     geom_t **const SFEM_RESTRICT      xyz,
                                     const real_t                      mu,
                                     const real_t                      lambda,
                                     const real_t *const SFEM_RESTRICT u,
                                     real_t *const SFEM_RESTRICT       values);

/// Affine optimized apply: uses cached per-element (HEX8) or per-macro (semistructured hex) adjugate and det J.
int linear_elasticity_apply_adjugate_aos(const smesh::ElemType                 element_type,
                                         const ptrdiff_t                       nelements,
                                         const ptrdiff_t                       nnodes,
                                         idx_t **const SFEM_RESTRICT           elements,
                                         geom_t **const SFEM_RESTRICT          points,
                                         const jacobian_t *const SFEM_RESTRICT jacobian_adjugate,
                                         const geom_t *const SFEM_RESTRICT     jacobian_determinant,
                                         const real_t                          mu,
                                         const real_t                          lambda,
                                         const real_t *const SFEM_RESTRICT     u,
                                         real_t *const SFEM_RESTRICT           values);

/// In the caller's parallel region (sfem_team.h): every thread calls it.
int linear_elasticity_apply_adjugate_aos_team(const smesh::ElemType                 element_type,
                                              const ptrdiff_t                       nelements,
                                              const ptrdiff_t                       nnodes,
                                              idx_t **const SFEM_RESTRICT           elements,
                                              geom_t **const SFEM_RESTRICT          points,
                                              const jacobian_t *const SFEM_RESTRICT jacobian_adjugate,
                                              const geom_t *const SFEM_RESTRICT     jacobian_determinant,
                                              const real_t                          mu,
                                              const real_t                          lambda,
                                              const real_t *const SFEM_RESTRICT     u,
                                              real_t *const SFEM_RESTRICT           values);

/// Affine apply with SoA adjugate streams (HEX8): adj[d][e], det[e].
int linear_elasticity_apply_adjugate_soa(const smesh::ElemType                          element_type,
                                         const ptrdiff_t                                nelements,
                                         const ptrdiff_t                                nnodes,
                                         idx_t **const SFEM_RESTRICT                    elements,
                                         geom_t **const SFEM_RESTRICT                   points,
                                         const jacobian_t *const SFEM_RESTRICT *const   jacobian_adjugate,
                                         const geom_t *const SFEM_RESTRICT              jacobian_determinant,
                                         const real_t                                   mu,
                                         const real_t                                   lambda,
                                         const real_t *const SFEM_RESTRICT              u,
                                         real_t *const SFEM_RESTRICT                    values);

/// In the caller's parallel region (sfem_team.h): every thread calls it.
int linear_elasticity_apply_adjugate_soa_team(const smesh::ElemType                          element_type,
                                              const ptrdiff_t                                nelements,
                                              const ptrdiff_t                                nnodes,
                                              idx_t **const SFEM_RESTRICT                    elements,
                                              geom_t **const SFEM_RESTRICT                   points,
                                              const jacobian_t *const SFEM_RESTRICT *const   jacobian_adjugate,
                                              const geom_t *const SFEM_RESTRICT              jacobian_determinant,
                                              const real_t                                   mu,
                                              const real_t                                   lambda,
                                              const real_t *const SFEM_RESTRICT              u,
                                              real_t *const SFEM_RESTRICT                    values);

/// Element types that support linear_elasticity_apply_adjugate_aos (HEX8 and HEX-family SS).
int linear_elasticity_is_opt(smesh::ElemType element_type);

/// 1 if linear_elasticity_apply_aos has a kernel; 0 for WEDGE/PYRAMID and other gaps.
int linear_elasticity_has_kernel(smesh::ElemType element_type);

/// Whether linear_elasticity_block_diag_sym_aos has a kernel for the element.
bool linear_elasticity_block_diag_sym_supported(const smesh::ElemType element_type);

int linear_elasticity_block_diag_sym_aos(const smesh::ElemType        element_type,
                                         const ptrdiff_t              nelements,
                                         const ptrdiff_t              nnodes,
                                         idx_t **const SFEM_RESTRICT  elements,
                                         geom_t **const SFEM_RESTRICT points,
                                         const real_t                 mu,
                                         const real_t                 lambda,
                                         real_t *const                out);

int linear_elasticity_block_diag_sym_soa(const smesh::ElemType        element_type,
                                         const ptrdiff_t              nelements,
                                         const ptrdiff_t              nnodes,
                                         idx_t **const SFEM_RESTRICT  elements,
                                         geom_t **const SFEM_RESTRICT points,
                                         const real_t                 mu,
                                         const real_t                 lambda,
                                         real_t **const SFEM_RESTRICT out);

// Block sparse row (BSR) https://docs.nvidia.com/cuda/cusparse/index.html#cusparse-storage-formats
int linear_elasticity_bsr(const smesh::ElemType              element_type,
                          const ptrdiff_t                    nelements,
                          const ptrdiff_t                    nnodes,
                          idx_t **const SFEM_RESTRICT        elems,
                          geom_t **const SFEM_RESTRICT       xyz,
                          const real_t                       mu,
                          const real_t                       lambda,
                          const count_t *const SFEM_RESTRICT rowptr,
                          const idx_t *const SFEM_RESTRICT   colidx,
                          real_t *const SFEM_RESTRICT        values);

int linear_elasticity_bcrs_sym(const smesh::ElemType              element_type,
                               const ptrdiff_t                    nelements,
                               const ptrdiff_t                    nnodes,
                               idx_t **const SFEM_RESTRICT        elems,
                               geom_t **const SFEM_RESTRICT       xyz,
                               const real_t                       mu,
                               const real_t                       lambda,
                               const count_t *const SFEM_RESTRICT rowptr,
                               const idx_t *const SFEM_RESTRICT   colidx,
                               const ptrdiff_t                    block_stride,
                               real_t **const SFEM_RESTRICT       diag_values,
                               real_t **const SFEM_RESTRICT       off_diag_values);

int linear_elasticity_objective_steps_aos(const smesh::ElemType             element_type,
                                          const ptrdiff_t                   nelements,
                                          const ptrdiff_t                   stride,
                                          const ptrdiff_t                   nnodes,
                                          idx_t **const SFEM_RESTRICT       elements,
                                          geom_t **const SFEM_RESTRICT      points,
                                          const real_t                      mu,
                                          const real_t                      lambda,
                                          const real_t *const SFEM_RESTRICT u,
                                          const real_t *const SFEM_RESTRICT inc,
                                          const int                         nsteps,
                                          const real_t *const               steps,
                                          real_t *const SFEM_RESTRICT       out);

#ifdef __cplusplus
}
#endif
#endif  // LINEAR_ELASTICITY_H
