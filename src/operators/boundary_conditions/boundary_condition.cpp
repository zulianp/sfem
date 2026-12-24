#include "boundary_condition.hpp"

#include "dirichlet.hpp"
#include "sfem_defs.hpp"

#include <assert.h>
#include <math.h>
#include <string.h>

void boundary_condition_create(boundary_condition_t *const bc,
                               const ptrdiff_t local_size,
                               const ptrdiff_t global_size,
                               idx_t *const idx,
                               // const int idx_giveup_ownership,
                               const int component,
                               const real_t value,
                               real_t *const values
                               // ,
                               // const int values_giveup_ownership
                               ) {
    bc->local_size = local_size;
    bc->global_size = global_size;

    // if (idx_giveup_ownership) {
        bc->idx = idx;
    // } else {
    //     bc->idx = (idx_t *)malloc(local_size * sizeof(idx_t));
    //     memcpy(bc->idx, idx, sizeof(idx_t) * local_size);
    // }

    bc->component = component;
    bc->value = value;

    // if (values_giveup_ownership) {
        bc->values = values;
    // } else {
    //     bc->values = (real_t *)malloc(local_size * sizeof(real_t));
    // }
}

// void add_neumann_condition_to_gradient_vec(const smesh::ElemType element_type,
//                                            geom_t **const SFEM_RESTRICT points,
//                                            const int n_conditions,
//                                            const boundary_condition_t *const cond,
//                                            const int block_size,
//                                            real_t *g) {
//     for (int i = 0; i < n_conditions; i++) {
//         surface_forcing_function_vec(side_type(element_type),
//                                      cond[i].local_size,
//                                      cond[i].idx,
//                                      points,
//                                      -  // Use negative sign since we are on LHS
//                                      cond[i].value,
//                                      block_size,
//                                      cond[i].component,
//                                      g);
//     }
// }

void destroy_conditions(const int n_conditions, boundary_condition_t *cond) {
    for (int i = 0; i < n_conditions; i++) {
        free(cond[i].idx);
    }

    free(cond);
}
