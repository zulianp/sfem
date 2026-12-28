#ifndef SFEM_SSHEX8_LAPLACIAN_H
#define SFEM_SSHEX8_LAPLACIAN_H

#include <stddef.h>
#include "sfem_base.hpp"

#ifdef __cplusplus
extern "C" {
#endif

int affine_sshex8_laplacian_bjacobi_fff(const int                             level,
                                        const ptrdiff_t                       nelements,
                                        idx_t **const SFEM_RESTRICT           elements,
                                        const jacobian_t *const SFEM_RESTRICT g_fff,
                                        const uint16_t *const                 count,
                                        const mask_t *const                   mask,
                                        const real_t *const SFEM_RESTRICT     diag,
                                        const real_t *const SFEM_RESTRICT     rhs,
                                        real_t *const SFEM_RESTRICT           u);

#ifdef __cplusplus
}
#endif
#endif  // SFEM_SSHEX8_LAPLACIAN_H
