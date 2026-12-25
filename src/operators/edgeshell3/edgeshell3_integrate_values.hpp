#ifndef EDGESHELL3_INTEGRATE_VALUES_H
#define EDGESHELL3_INTEGRATE_VALUES_H

#include "sfem_base.hpp"
#include "stddef.h"

#ifdef __cplusplus
extern "C" {
#endif

int edgeshell3_integrate_value_team(const ptrdiff_t              nelements,
                                    const ptrdiff_t              nnodes,
                                    idx_t **const SFEM_RESTRICT  elements,
                                    geom_t **const SFEM_RESTRICT points,
                                    const real_t                 value,
                                    const int                    block_size,
                                    const int                    component,
                                    real_t *const SFEM_RESTRICT  out);

int edgeshell3_integrate_values_team(const ptrdiff_t                   nelements,
                                     const ptrdiff_t                   nnodes,
                                     idx_t **const SFEM_RESTRICT       elements,
                                     geom_t **const SFEM_RESTRICT      points,
                                     const real_t                      scale_factor,
                                     const real_t *const SFEM_RESTRICT values,
                                     const int                         block_size,
                                     const int                         component,
                                     real_t *const SFEM_RESTRICT       out);

#ifdef __cplusplus
}
#endif

#endif  // EDGESHELL3_INTEGRATE_VALUES_H
