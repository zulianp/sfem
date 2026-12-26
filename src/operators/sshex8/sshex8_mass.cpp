#include "sshex8_mass.hpp"

#include "sfem_defs.hpp"

#include "hex8_inline_cpu.hpp"
#include "hex8_mass_inline_cpu.hpp"
#include "hex8_quadrature.hpp"
#include "line_quadrature.hpp"
#include "sshex8.hpp"
#include "sshex8_loops.hpp"

int affine_sshex8_mass_lumped(const int       level,
                              const ptrdiff_t nelements,
                              ptrdiff_t /*interior_start*/,
                              idx_t **const SFEM_RESTRICT  elements,
                              geom_t **const SFEM_RESTRICT std_hex8_points,
                              real_t *const SFEM_RESTRICT  diag) {
    const int       n_qp = q27_n;
    const scalar_t *qx   = q27_x;
    const scalar_t *qy   = q27_y;
    const scalar_t *qz   = q27_z;
    const scalar_t *qw   = q27_w;
    const scalar_t  h    = 1. / level;

#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<accumulator_t, 1> v(level);

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            scalar_t x[8];
            scalar_t y[8];
            scalar_t z[8];
            nodes.gather(elements, e);
            nodes.coordinates(std_hex8_points, x, y, z);
            v.clear();

            accumulator_t mass_lumped[8] = {0};
            for (int k = 0; k < n_qp; k++) {
                hex8_lumped_mass_points(x, y, z, qx[k], qy[k], qz[k], qw[k], mass_lumped);
            }

            for (int i = 0; i < 8; i++) {
                mass_lumped[i] *= (h * h * h);
            }

            sshex8_micro_elements(level, [&](const int, const int, const int, const int *const SFEM_RESTRICT lev) {
                v.add_micro(lev, mass_lumped);
            });

            v.scatter(nodes, 1, diag);
        }
    }

    return SFEM_SUCCESS;
}
