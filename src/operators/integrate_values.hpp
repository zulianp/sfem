#ifndef INTEGRATE_VALUES_H
#define INTEGRATE_VALUES_H

#include "sfem_base.hpp"
#include "stddef.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Called by every thread of a parallel region, which they do not wait for each other in: the integrals of a
/// constant, or of a value per element, against the shape functions, added to `out`.
int integrate_value_team(const int                    element_type,
                         const ptrdiff_t              nelements,
                         const ptrdiff_t              nnodes,
                         idx_t **const SFEM_RESTRICT  elems,
                         geom_t **const SFEM_RESTRICT xyz,
                         const real_t                 value,
                         const int                    block_size,
                         const int                    component,
                         real_t *const SFEM_RESTRICT  out);

int integrate_values_team(const int                         element_type,
                          const ptrdiff_t                   nelements,
                          const ptrdiff_t                   nnodes,
                          idx_t **const SFEM_RESTRICT       elems,
                          geom_t **const SFEM_RESTRICT      xyz,
                          const real_t                      scale_factor,
                          const real_t *const SFEM_RESTRICT values,
                          const int                         block_size,
                          const int                         component,
                          real_t *const SFEM_RESTRICT       out);

#ifdef __cplusplus
}
#endif

#endif  // INTEGRATE_VALUES_H
