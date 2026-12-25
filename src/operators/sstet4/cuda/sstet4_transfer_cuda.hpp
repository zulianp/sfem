#ifndef SFEM_SSTET4_TRANSFER_CUDA_HPP
#define SFEM_SSTET4_TRANSFER_CUDA_HPP

#include <stddef.h>
#include <stdint.h>

#include "sfem_base.hpp"
#include "sfem_defs.hpp"

#ifdef __cplusplus
extern "C" {
#endif

/// The transfers between two levels of a semi-structured tetrahedral block. Node i of a fine macro element
/// (`fine_nxe` of them) interpolates four nodes of the coarse one: `coarse_nodes[4 * i + k]`, rows of
/// `coarse_elements`, with `weights[4 * i + k]` (real_type).

/// fine = P coarse, written once per element a node is of.
int cu_sstet4_prolongate(const ptrdiff_t                     nelements,
                         const int                           fine_nxe,
                         const int *const SFEM_RESTRICT      coarse_nodes,
                         const void *const SFEM_RESTRICT     weights,
                         idx_t **const SFEM_RESTRICT         coarse_elements,
                         idx_t **const SFEM_RESTRICT         fine_elements,
                         const int                           block_size,
                         const enum smesh::PrimitiveType     real_type,
                         const void *const SFEM_RESTRICT     coarse,
                         void *const SFEM_RESTRICT           fine,
                         void                               *stream);

/// coarse += P^T fine, with `incidence` the macro elements a fine node is of.
int cu_sstet4_restrict(const ptrdiff_t                     nelements,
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
                       void                               *stream);

#ifdef __cplusplus
}
#endif

#endif  // SFEM_SSTET4_TRANSFER_CUDA_HPP
