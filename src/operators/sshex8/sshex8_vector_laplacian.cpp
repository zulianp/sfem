#include "sshex8_vector_laplacian.hpp"

#include "hex8_inline_cpu.hpp"
#include "hex8_laplacian_inline_cpu.hpp"

#include "hex8_quadrature.hpp"
#include "sshex8_skeleton_stencil.hpp"
#include "stencil3.hpp"
#include "tet4_inline_cpu.hpp"

#include <math.h>
#include <stdio.h>

#include "sshex8.hpp"
#include "sshex8_loops.hpp"

int affine_sshex8_vector_laplacian_apply_fff(const int                             level,
                                             const ptrdiff_t                       nelements,
                                             idx_t **const SFEM_RESTRICT           elements,
                                             const jacobian_t *const SFEM_RESTRICT g_fff,
                                             const int                             vector_size,
                                             const ptrdiff_t                       stride,
                                             real_t **const SFEM_RESTRICT          u,
                                             real_t **const SFEM_RESTRICT          values) {
#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<scalar_t, 1>      eu(level);
        SSHex8Values<accumulator_t, 1> v(level);

        const scalar_t h = 1. / level;

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e);

            scalar_t fff[6];
            for (int d = 0; d < 6; d++) {
                // Sub fff
                fff[d] = g_fff[e * 6 + d] * h;
            }

            accumulator_t laplacian_matrix[8 * 8];
            hex8_laplacian_matrix_fff_integral(fff, laplacian_matrix);
            scalar_t laplacian_stencil[3 * 3 * 3];
            hex8_matrix_to_stencil(laplacian_matrix, laplacian_stencil);

            for (int b = 0; b < vector_size; b++) {
                eu.gather(nodes, stride, u[b]);
                v.clear();

                sshex8_stencil(level + 1, level + 1, level + 1, laplacian_stencil, eu.data[0], v.data[0]);

                // This is slowing down things
                sshex8_surface_stencil(level + 1,
                                       level + 1,
                                       level + 1,
                                       1,
                                       level + 1,
                                       (level + 1) * (level + 1),
                                       laplacian_matrix,
                                       eu.data[0],
                                       v.data[0]);

                v.scatter(nodes, stride, values[b]);
            }
        }
    }

    return SFEM_SUCCESS;
}
