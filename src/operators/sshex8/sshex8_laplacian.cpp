#include "sshex8_laplacian.hpp"

#include "hex8_laplacian_inline_cpu.hpp"
#include "sfem_mask.hpp"
#include "sshex8_skeleton_stencil.hpp"
#include "stencil3.hpp"
#include "stencil_cg.hpp"

#include <stdlib.h>
#include <string.h>

#include "sshex8.hpp"

int affine_sshex8_laplacian_bjacobi_fff(const int                             level,
                                        const ptrdiff_t                       nelements,
                                        idx_t **const SFEM_RESTRICT           elements,
                                        const jacobian_t *const SFEM_RESTRICT g_fff,
                                        const uint16_t *const                 count,
                                        const mask_t *const                   mask,
                                        const real_t *const SFEM_RESTRICT     /*diag*/,
                                        const real_t *const SFEM_RESTRICT     rhs,
                                        real_t *const SFEM_RESTRICT           u) {
    const int           nxe             = sshex8_nxe(level);
    const int           levelp2         = level + 2;
    const int           gnxe            = (level + 3) * (level + 3) * (level + 3);
    const int           nn              = level + 3;
    static const real_t over_relaxation = 1;

#pragma omp parallel
    {
        // Allocation per thread
        idx_t    *ev    = (idx_t *)malloc(nxe * sizeof(idx_t));
        scalar_t *eu    = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *erhs  = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *r     = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *p     = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *Ap    = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        int      *emask = (int *)calloc(gnxe, sizeof(int));

        accumulator_t laplacian_matrix[8 * 8];
        scalar_t      laplacian_stencil[3 * 3 * 3];

        const scalar_t h = 1. / level;

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            {  // Gather elemental data
                scalar_t fff[6];
                for (int d = 0; d < 6; d++) {
                    fff[d] = g_fff[e * 6 + d] * h;
                }

                // Gather elemental data
                for (int d = 0; d < nxe; d++) {
                    ev[d] = elements[d][e];
                }

                for (int zi = 1; zi < levelp2; zi++) {
                    for (int yi = 1; yi < levelp2; yi++) {
                        for (int xi = 1; xi < levelp2; xi++) {
                            const int   glidx = sshex8_lidx(levelp2, xi, yi, zi);
                            const int   lidx  = sshex8_lidx(level, xi - 1, yi - 1, zi - 1);
                            const idx_t gidx  = ev[lidx];
                            emask[glidx]      = !!(mask[(gidx) / (sizeof(mask_t) * 8)] & (1 << ((gidx) % (sizeof(mask_t) * 8))));
                            erhs[glidx]       = rhs[gidx];
                        }
                    }
                }

                hex8_laplacian_matrix_fff_integral(fff, laplacian_matrix);
                hex8_matrix_to_stencil(laplacian_matrix, laplacian_stencil);
                // FIXME Handle Neumann conditions
            }

            memset(eu, 0, gnxe * sizeof(scalar_t));

            sshex8_stencil_c_cg(10,
                                0,
                                0,
                                // Grid info
                                nn,
                                nn,
                                nn,
                                laplacian_stencil,
                                emask,
                                erhs,
                                // Temps
                                r,
                                p,
                                Ap,
                                // Out
                                eu);

            // Scatter elemental data
            for (int zi = 1; zi < levelp2; zi++) {
                for (int yi = 1; yi < levelp2; yi++) {
                    for (int xi = 1; xi < levelp2; xi++) {
                        int glidx = sshex8_lidx(levelp2, xi, yi, zi);
                        if (emask[glidx]) continue;

                        const int   lidx = sshex8_lidx(level, xi - 1, yi - 1, zi - 1);
                        const idx_t gidx = ev[lidx];

#pragma omp atomic update
                        u[gidx] += over_relaxation * eu[glidx] / count[gidx];
                    }
                }
            }
        }

        // Clean-up
        free(ev);
        free(emask);
        free(eu);
        free(erhs);
        free(r);
        free(p);
        free(Ap);
    }

    return SFEM_SUCCESS;
}
